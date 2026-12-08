"""Summarize native loop readouts and measure actual early-exit budget latency."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics
import time


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def quantile(values, p):
    values = sorted(values)
    index = p * (len(values) - 1)
    lo = int(index)
    hi = min(len(values) - 1, lo + 1)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def summarize(path, out):
    rows = read(path)
    if not rows or len(rows) != len({row["item_id"] for row in rows}):
        raise ValueError("Summarize exactly one prediction per input")
    expected = 4 if rows[0]["model"].startswith("lev-") else 8
    summary = []
    groups = defaultdict(list)
    for row in rows:
        if row["model"] != rows[0]["model"] or len(row["loop_probabilities"]) != expected:
            raise ValueError("Expected a full native trajectory")
        h = row["loop_probabilities"]
        if any(len(p) != len(row["choices"]) for p in h) or h[-1] != row["probs"]:
            raise ValueError("Unexpected option order or final readout")
        row["state_correct"] = [p.index(max(p)) == row["gold"] for p in h]
        groups["benchmark", row["benchmark"], row["variant"]].append(row)
        if row["variant"] == "original":
            groups["group", row["group"], "original"].append(row)
            if row["group"] == "controlled":
                groups["shape_depth", f'{row["shape"]}-{row["depth"]}', "original"].append(row)
    for (level, stratum, variant), values in sorted(groups.items()):
        n = len(values)
        for t in range(expected):
            truth = [r["state_correct"][t] for r in values]
            prev = [r["state_correct"][t - 1] for r in values]
            w2c = sum(a and not b for a, b in zip(truth, prev)) if t else None
            c2w = sum(not a and b for a, b in zip(truth, prev)) if t else None
            paired = defaultdict(list)
            for r in values:
                paired[r["base_id"]].append(int(r["state_correct"][t]) - int(r["state_correct"][0]))
            clusters = [(sum(v), len(v)) for v in paired.values()]
            delta = sum(s for s, _ in clusters) / n
            low = high = delta
            if len(clusters) > 1 and any(s != 0 for s, _ in clusters):
                rng = random.Random(20261203)
                means = []
                for _ in range(2000):
                    draws = rng.choices(clusters, k=len(clusters))
                    means.append(sum(s for s, _ in draws) / sum(size for _, size in draws))
                low, high = quantile(means, 0.025), quantile(means, 0.975)
            summary.append(dict(model=values[0]["model"], level=level, stratum=stratum, variant=variant,
                                loop=t+1, n=n, correct=sum(truth), accuracy=sum(truth)/n,
                                mean_p_gold=statistics.mean(r["loop_probabilities"][t][r["gold"]] for r in values),
                                delta_from_first=delta, paired_lo=low, paired_hi=high,
                                adjacent_w2c=w2c, previous_wrong=n-sum(prev) if t else None,
                                w2c_rate=w2c/(n-sum(prev)) if t and sum(prev)<n else None,
                                adjacent_c2w=c2w, previous_correct=sum(prev) if t else None,
                                c2w_rate=c2w/sum(prev) if t and sum(prev) else None))
    write_table(out, summary)


def latency(a):
    from importlib.metadata import version
    import platform
    import socket
    import torch
    from system_one_math_models import load_adapter
    from system_one_math_run import predict

    panels = defaultdict(list)
    for row in read(a.input):
        if row["variant"] == "original":
            panels[row["benchmark"]].append(row)
    panel = [min(values, key=lambda r: hashlib.sha256(("sansi-latency-v1" + r["item_id"]).encode()).digest())
             for _, values in sorted(panels.items())]
    if not panel:
        raise ValueError("No original inputs")
    torch.manual_seed(20261203)
    torch.set_num_threads(4)
    device = torch.device(a.device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    model = load_adapter(a.model, device=a.device, model_dir=a.model_dir, backbone_dir=a.backbone_dir)
    sync()
    jobs = [(t, row) for row in panel for t in range(1, 9)]
    random.Random(20261203).shuffle(jobs)
    evidence = []
    results = {}
    for t in range(1, 9):
        predict(model, panel[0], t)
    sync()
    for t, row in jobs:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync()
        start = time.perf_counter()
        pred = predict(model, row, t)
        sync()
        ms = 1000 * (time.perf_counter()-start)
        results[row["item_id"], t] = pred["probabilities"]
        evidence.append(dict(model=a.model, revision=model.revision, item_id=row["item_id"],
                             benchmark=row["benchmark"], n_tokens=pred["input_tokens"], gold=row["gold"],
                             loop=t, probabilities=pred["probabilities"], warm_latency_ms=ms,
                             peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None))
        if t == 8:
            row["reference"] = pred["loop_probabilities"]
    max_diff = max(abs(p-q) for row in panel for t in range(1,9)
                   for p,q in zip(row["reference"][t-1], results[row["item_id"], t], strict=True))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"budget_measurements.jsonl").write_text("".join(json.dumps(r)+"\n" for r in evidence), "utf-8")
    config = dict(input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),
                  sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  host=socket.gethostname(), device=a.device, python=platform.python_version(),
                  gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None, torch=str(torch.__version__),
                  transformers=version("transformers"), peft=version("peft"), cuda=torch.version.cuda,
                  seed=20261203, batch=1, warmup="one discarded native request per budget",
                  timing="warm wall clock including encode, native forward, CPU conversion; synchronized before/after",
                  sample="one deterministic original per benchmark, identical for all budgets",
                  samples_per_budget=len(panel), max_absolute_difference_vs_full_trajectory=max_diff)
    (a.out/"budget_config.json").write_text(json.dumps(config, indent=2)+"\n", "utf-8")
    write_table(a.out/"budget_latency.csv", [
        dict(loop=t, n=len(ms), mean_ms=statistics.mean(ms), p50_ms=quantile(ms,.5), p95_ms=quantile(ms,.95))
        for t in range(1,9) for ms in [[r["warm_latency_ms"] for r in evidence if r["loop"]==t]]])


def parity(a):
    """Compare saved hot-path scores with the upstream, public single-decision API."""
    import sansi.hub
    import sansi.model
    from system_one_math_models import RELEASES
    from system_one_math_run import INSTRUCTION

    rows = read(a.input)
    model, tok = sansi.hub.load(str(a.model_dir), device=a.device, backbone=str(a.backbone_dir))
    row = rows[0]
    native = sansi.hub.decide(model, tok, state=row["question"], question=INSTRUCTION,
                              options=row["choices"], loops=8)
    delta = max(abs(p-q) for a1, a2 in zip(native, row["loop_probabilities"], strict=True)
                for p,q in zip(a1,a2, strict=True))
    cfg = json.loads((a.model_dir/"sansi_config.json").read_bytes())
    paths = {
        "native_hub.py": Path(sansi.hub.__file__), "native_model.py": Path(sansi.model.__file__),
        **{f"adapter/{p.name}": p for p in a.model_dir.glob("*.safetensors")},
        **{f"base/{p.name}": p for p in a.backbone_dir.iterdir() if p.suffix in (".py", ".safetensors")},
    }
    checksums = {}
    for name, path in paths.items():
        with path.open("rb") as f:
            checksums[name] = hashlib.file_digest(f,"sha256").hexdigest()
    result = dict(model=RELEASES[a.model], backbone=cfg["backbone"], backbone_revision=cfg["backbone_revision"],
                  official_code_sha="a8ad5e6f4059b21a9c23cb77b7ef428b679ad120",
                  item_id=row["item_id"], maximum_probability_difference=delta,
                  reference_probabilities=native, file_sha256=checksums)
    if delta > 1e-5:
        raise ValueError(f"Native API parity check failed with delta {delta}")
    a.out.write_text(json.dumps(result, indent=2)+"\n", "utf-8")


def compare(left, right, out):
    """Pair the same inputs across two models or two hardware protocols."""
    sources = []
    for path in (left, right):
        rs = read(path)
        table = {r["item_id"]: r for r in rs}
        if len(rs) != len(table):
            raise ValueError("Duplicated item in a loop comparison")
        sources.append(table)
    before, after = sources
    groups = defaultdict(list)
    for k in sorted(before.keys() & after.keys()):
        l, r = before[k], after[k]
        if any(l[f] != r[f] for f in ("question", "choices", "option_ids", "gold", "group", "variant")):
            raise ValueError("Two predictions with the same identity differ in question, gold or option order")
        groups["all_shared_inputs", "all"].append((l,r))
        groups[r["group"], r["variant"]].append((l,r))
    if not groups:
        raise ValueError("No shared questions")
    result = []
    for (group, variant), pairs in sorted(groups.items()):
        for t in range(8):
            lw = rw = w2c = c2w = changes = 0
            delta = 0.0
            for l, r in pairs:
                p, q = l["loop_probabilities"][t], r["loop_probabilities"][t]
                x, y = p.index(max(p)), q.index(max(q))
                lc, rc = x == l["gold"], y == r["gold"]
                lw += lc
                rw += rc
                c2w += lc and not rc
                w2c += rc and not lc
                changes += x != y
                delta = max(delta, max(abs(a-b) for a,b in zip(p,q,strict=True)))
            result.append(dict(left_model=l["model"], right_model=r["model"], group=group, variant=variant,
                               left_protocol=l["protocol"], right_protocol=r["protocol"], loop=t+1,
                               n=len(pairs), left_correct=lw, right_correct=rw, choice_changes=changes,
                               wrong_to_correct=w2c, correct_to_wrong=c2w, max_abs_p_delta=delta))
    write_table(out, result)


def figure(core_dirs, timing_dirs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def table(path):
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), constrained_layout=True)
    colors = ("#126B89", "#A64C2E")
    for core, timings, color in zip(core_dirs, timing_dirs, colors, strict=True):
        rows = table(core / "loops.csv")
        name = rows[0]["model"].replace("sansi-", "SanSi-").replace("b", "B")
        for ax, group, title in zip(axes[:2], ("native_math", "controlled"), ("Native math", "Controlled arithmetic")):
            sel = [r for r in rows if r["level"] == "group" and r["stratum"] == group and r["variant"] == "original"]
            if len(sel) != 8:
                raise ValueError("Missing trained loop budget")
            ax.plot([int(r["loop"]) for r in sel], [100*float(r["accuracy"]) for r in sel],
                    label=name, color=color, lw=2.3, marker="o", ms=4)
            ax.set_title(f"{title} ({sel[0]['n']} questions)", fontsize=11)
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(0, 80)
        times = table(timings / "budget_latency.csv")
        axes[2].plot([int(r["loop"]) for r in times], [float(r["p50_ms"])/1000 for r in times],
                     color=color, lw=2.3, marker="o", ms=4)
        axes[2].plot([int(r["loop"]) for r in times], [float(r["p95_ms"])/1000 for r in times],
                     color=color, lw=1.3, ls="--")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    axes[2].set_title("Warm latency (16 shared questions)", fontsize=11)
    axes[2].set_ylabel("Seconds per decision")
    axes[2].set_ylim(bottom=0)
    for ls, percentile in (("-", "P50"), ("--", "P95")):
        axes[2].plot([], [], color="#444444", ls=ls, label=percentile)
    axes[2].legend(frameon=False, loc="upper left", fontsize=9)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#D9DDDF", alpha=.8, lw=.7)
        ax.set_xlabel("Loop budget")
        ax.set_xticks(range(1,9))
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    parsers = p.add_subparsers(dest="mode", required=True)
    analysis = parsers.add_parser("summarize")
    timing = parsers.add_parser("latency")
    check = parsers.add_parser("parity")
    paired = parsers.add_parser("compare")
    paired.add_argument("--left", type=Path, required=True)
    paired.add_argument("--right", type=Path, required=True)
    paired.add_argument("--out", type=Path, required=True)
    plot = parsers.add_parser("figure")
    plot.add_argument("--core", type=Path, nargs=2, required=True)
    plot.add_argument("--timing", type=Path, nargs=2, required=True)
    plot.add_argument("--out", type=Path, required=True)
    for parser in (analysis, timing, check):
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
    for parser in (timing, check):
        parser.add_argument("--model", choices=["sansi-1.4b", "sansi-2.6b"], required=True)
        parser.add_argument("--model-dir", type=Path, required=True)
        parser.add_argument("--backbone-dir", type=Path, required=True)
        parser.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.mode == "summarize":
        summarize(args.input, args.out)
    elif args.mode == "compare":
        compare(args.left, args.right, args.out)
    elif args.mode == "figure":
        figure(args.core, args.timing, args.out)
    elif args.mode == "latency":
        latency(args)
    else:
        parity(args)
