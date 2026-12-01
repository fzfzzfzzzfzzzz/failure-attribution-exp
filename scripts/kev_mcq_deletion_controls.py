"""Reinsert one dropped option at the original or final slot, using natural or length-matched placeholder text."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kev_mcq_deletion"
DATA = ROOT / "data/processed/kev_mcq_deletion/validation_sample.jsonl"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def order(*parts):
    return hashlib.sha256("|".join(("mcq-controls-v1",) + parts).encode()).digest()


def winners(scores):
    return [key for key, val in scores.items() if val == max(scores.values())]


def select_cases(raw_path):
    questions = {(q["dataset"], q["id"]): q for q in read_rows(DATA)}
    sensitive, robust = defaultdict(list), defaultdict(list)
    for pred in read_rows(raw_path):
        if pred["arm"] != "stem_only":
            continue
        dataset, qid, gold = pred["dataset"], pred["id"], pred["answerKey"]
        scores = pred["full"]["logits"]
        if winners(scores) != [gold]:
            continue
        margin = scores[gold] - max(v for k, v in scores.items() if k != gold)
        deleted = {k: r["logits"] for k, r in pred["deleted"].items() if k != gold}
        flips = [k for k, values in deleted.items() if len(winners(values)) == 1 and winners(values) != [gold]]
        row = dict(**questions[dataset, qid], margin=margin, full=scores, deleted=deleted)
        if flips:
            row["drop"] = min(flips, key=lambda k: order(dataset, qid, k))
            sensitive[dataset].append(row)
        elif all(winners(values) == [gold] for values in deleted.values()):
            robust[dataset].append(row)
    for dataset, rows in sensitive.items():
        rows.sort(key=lambda r: order(dataset, r["id"]))
    chosen = []
    while len(chosen) < 12 and any(sensitive.values()):
        for dataset in sorted(sensitive):
            if sensitive[dataset] and len(chosen) < 12:
                chosen.append(sensitive[dataset].pop(0))
    result = []
    for hit in chosen:
        dataset = hit["dataset"]
        keys = list(hit["full"])
        slot = keys.index(hit["drop"])
        matches = robust[dataset]
        if not matches:
            raise ValueError(f"No stable control in {dataset}")
        def cost(candidate):
            other = list(candidate["full"])
            same_slot = slot < len(other) and other[slot] != candidate["answerKey"]
            return (not same_slot, abs(len(keys) - len(other)), abs(hit["margin"] - candidate["margin"]),
                    order(dataset, candidate["id"]))
        control = min(matches, key=cost)
        matches.remove(control)
        control["drop"] = min(control["deleted"], key=lambda k: (abs(list(control["full"]).index(k) - slot),
                                                              order(dataset, control["id"], k)))
        for case, group in ((hit, "sensitive"), (control, "stable")):
            drop = case["drop"]
            result.append(dict(dataset=dataset, id=case["id"], question=case["question"],
                               choices=case["choices"], gold=case["answerKey"], margin=case["margin"],
                               drop=drop, group=group, matched_to=hit["id"], full=case["full"],
                               reduced=case["deleted"][drop]))
    write_rows(OUT / "control_cases.jsonl", result)
    print(f"Selected {len(chosen)} sensitive and {len(chosen)} stable questions")


def placeholders(tokenizer, label, original):
    from kev.api import option_text
    from kev.model import user_tokens
    def span(text):
        return user_tokens(tokenizer, option_text(label, text))
    target = len(span(original))
    values = []
    for words in (("blank", "X", "box"), ("unused", "Z", "dot")):
        for word in words:
            for n in range(1, target + 2):
                candidate = " ".join([word] * n)
                if len(span(candidate)) == target and candidate.casefold() != original.strip().casefold():
                    values.append(candidate)
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"Could not match {target} tokens for option {label!r}")
    assert len(set(values)) == 2
    return target, values


def run_controls(gpu):
    import fcntl
    from kev_mcq_deletion_run import REVISION, WEIGHTS, Scorer, digest, state_text

    root = Path.cwd()
    cache = root / ".cache/huggingface"
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(cache), HF_HUB_CACHE=str(cache / "hub"),
                      TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="3", KEV_DTYPE="bf16",
                      KEV_BACKEND="torch", KEV_FUSED="0", KEV_MERGE="0", KEV_CUDA_GRAPHS="0",
                      KEV_TEMPERATURE="1.0", KEV_PREFIX_CACHE="0", KEV_DATE_FACTS="0", KEV_MAX_BATCH="1")
    sys.path.insert(0, str(root / "vendor/kev"))
    case_file = OUT / "control_cases.jsonl"
    output = OUT / "wording_position.jsonl"
    with ExitStack() as stack:
        lock = stack.enter_context((root / f".cache/p2_gpu{gpu}.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        memory = int(subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used",
                                              "--format=csv,noheader,nounits"], text=True).strip())
        if memory > 700:
            raise RuntimeError(f"GPU {gpu} already has {memory} MiB in use")
        import torch
        from kev.checkpoint import Checkpoint, LoadOptions
        torch.manual_seed(42)
        torch.set_num_threads(3)
        ckdir = cache / "hub/models--jaredpalmer--kev-4b/snapshots" / REVISION
        assert all(digest(ckdir / name) == value for name, value in WEIGHTS.items())
        tok, model = Checkpoint(str(ckdir)).load("cuda", LoadOptions.from_env())
        assert model.hybrid and not model.option_isolation and model.head.temperature == 1.0 and not model.training
        runner = Scorer(tok, model, stack)
        rows = []
        for case in read_rows(case_file):
            menu = {c["label"]: c["text"] for c in case["choices"]}
            drop = case["drop"]
            target, alternatives = placeholders(tok, drop, menu[drop])
            reduced = {k:v for k,v in menu.items() if k != drop}
            state = state_text(case, "stem_only")
            observed, _, _ = runner.evaluate(state, reduced)
            probes = {}
            for family, text in zip(("natural", "blank", "unused"), (menu[drop], *alternatives), strict=True):
                for position in ("original", "last"):
                    changed = dict(menu) if position == "original" else dict(reduced)
                    changed[drop] = text
                    scores, _, _ = runner.evaluate(state, changed)
                    probes[f"{family}_{position}"] = scores
            expect_tokens = probes["natural_original"]["input_tokens"]
            assert all(vals["input_tokens"] == expect_tokens for vals in probes.values())
            error = max(abs(case[tag][k] - score[k]) for tag, score in (
                ("full", probes["natural_original"]["logits"]), ("reduced", observed["logits"])) for k in score)
            assert winners(case["full"]) == winners(probes["natural_original"]["logits"])
            assert winners(case["reduced"]) == winners(observed["logits"])
            rows.append(dict(**case, full_replay_max_logit_error=error, drop_span_tokens=target,
                             alternative_texts=alternatives, variants=probes, reduced_replay=observed))
            if len(rows) % 6 == 0:
                print("Completed", len(rows), flush=True)
        write_rows(output.with_suffix(".pending"), rows)
        output.with_suffix(".pending").replace(output)
        meta = dict(model_revision=REVISION, weights_sha256=WEIGHTS, device=torch.cuda.get_device_name(),
                    host=socket.gethostname(), torch=torch.__version__, control_inputs_sha256=digest(case_file),
                    source_sha256=digest(Path(__file__)), scorer_sha256=digest(root / "scripts/kev_mcq_deletion_run.py"),
                    output_sha256=digest(output), calls=7*len(rows))
        output.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def analyze(path):
    rows = read_rows(path)
    summary = {}
    for group in ("sensitive", "stable"):
        cases = [c for c in rows if c["group"] == group]
        counts = Counter()
        for case in cases:
            gold, drop = case["gold"], case["drop"]
            wins = {tag: winners(probe["logits"]) for tag,probe in case["variants"].items()}
            counts["questions"] += 1
            moved = list(case["full"])[-1] != drop
            counts["original_drop_not_last"] += moved
            counts["move_to_last_harmed"] += moved and wins["natural_last"] != [gold]
            counts["moved_option_itself_won"] += moved and wins["natural_last"] == [drop]
            counts["move_to_last_chose_same_wrong_as_removal"] += (
                moved and wins["natural_last"] == winners(case["reduced"]) and wins["natural_last"] != [gold])
            counts["drop_harmed"] += winners(case["reduced"]) != [gold]
            assert wins["natural_original"] == [gold]
            for position in ("original", "last"):
                changed = []
                for family in ("blank", "unused"):
                    tagged = wins[f"{family}_{position}"]
                    counts[f"placeholder_chosen_{position}"] += tagged == [drop]
                    counts[f"ties_{position}"] += len(tagged) != 1
                    changed.append(len(tagged) == 1 and tagged != [gold] and tagged != [drop])
                counts[f"at_least_one_placeholder_favors_surviving_wrong_{position}"] += any(changed)
                counts[f"both_placeholders_favor_surviving_wrong_{position}"] += all(changed)
                surviving_winners = [
                    winners({key: value for key, value in case["variants"][f"{family}_{position}"]["logits"].items()
                             if key != drop}) for family in ("blank", "unused")]
                counts[f"both_placeholders_gold_outranked_among_survivors_{position}"] += all(
                    len(win) == 1 and win != [gold] for win in surviving_winners)
                counts[f"both_placeholders_reproduce_removal_among_survivors_{position}"] += all(
                    win == winners(case["reduced"]) for win in surviving_winners)
                if position == "original":
                    reduced = winners(case["reduced"])
                    counts["both_placeholders_choose_deleted_run_winner"] += all(
                        wins[f"{fam}_{position}"] == reduced for fam in ("blank", "unused"))
        summary[group] = dict(counts)
    (OUT / "control_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "infer", "summarize"))
    parser.add_argument("--predictions", type=Path, default=OUT / "predictions.jsonl")
    parser.add_argument("--gpu", type=int, default=7)
    args = parser.parse_args()
    if args.action == "select":
        select_cases(args.predictions)
    elif args.action == "infer":
        run_controls(args.gpu)
    else:
        analyze(OUT / "wording_position.jsonl")
