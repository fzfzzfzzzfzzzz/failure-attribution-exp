"""Score completed native choice runs against the local key, paired by question."""
import csv
from collections import defaultdict
import io
import itertools
import json
import math
import numpy as np

from jev_family_panel import OUT, ROOT, dump_rows, key, read, sha, write
from p2_common import public_actor

MODELS = ("kev4b", "jeff", "kev9b", "clef")
DATASETS = ("AQuA-RAT", "CommonsenseQA", "RegisterMod10", "Who&When-Pro")


def index(rows):
    by_key = {key(row): row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError("Duplicate dataset and question ID")
    return by_key


def verified_run(model, public_path, facts=False):
    folder = OUT / model
    if facts:
        folder = folder / "facts"
    metadata_name = "metadata.json" if model == "kev9b" else "environment.json"
    metadata = json.loads((folder / metadata_name).read_bytes())
    predictions = folder / "predictions.jsonl"
    assert metadata.get("public_input_sha256", metadata.get("public_sha256")) == sha(public_path)
    assert metadata["predictions_sha256"] == sha(predictions)
    rows = read(predictions)
    assert len(rows) == metadata.get("rows", metadata.get("count"))
    return rows


def save_csv(path, records):
    buf = io.StringIO(newline="")
    out = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(records)
    write(path, buf.getvalue().encode())


def vector(row, ids):
    if row["ids"] != ids:
        raise ValueError(f"Candidate order changed on {key(row)}")
    p = row["probabilities"]
    if isinstance(p, dict):
        if set(p) != set(ids):
            raise ValueError("Probability keys differ from the options")
        p = [p[k] for k in ids]
    if len(p) != len(ids) or not all(math.isfinite(x) and 0 <= x <= 1 for x in p):
        raise ValueError(f"Invalid probabilities on {key(row)}")
    if abs(sum(p) - 1) > max(1e-5, len(p) * 5.1e-5):
        raise ValueError(f"Probability sum is {sum(p)}")
    top = row.get("choice", row.get("prediction", ids[p.index(max(p))]))
    if top not in ids or p[ids.index(top)] < max(p):
        raise ValueError(f"Choice inconsistent with distribution on {key(row)}")
    return p, top


def collect():
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    config = json.loads((ROOT / "configs/jev_family_20261203.json").read_bytes())
    public = index(read(OUT / "public.jsonl"))
    labels = index(read(OUT / "scoring_key.jsonl"))
    assert sha(OUT / "public.jsonl") == manifest["public_sha256"] == config["public_sha256"]
    assert sha(OUT / "scoring_key.jsonl") == manifest["scoring_key_sha256"]
    raw = {m: index(verified_run(m, OUT / "public.jsonl")) for m in MODELS if m != "kev4b"}
    assert public.keys() == labels.keys() and all(v.keys() == public.keys() for v in raw.values())
    scored = []
    for uid, item in public.items():
        target = labels[uid]
        ids = [c["id"] for c in item["candidates"]]
        assert target["panel"] == item["panel"]
        arms = {}
        for model in MODELS:
            if model == "kev4b":
                p, top = target["kev_probs"], target["kev_choice"]
                assert p[ids.index(top)] == max(p)
            else:
                r = raw[model][uid]
                assert r["panel"] == item["panel"]
                p, top = vector(r, ids)
            arm = dict(choice=top, correct=int(top in target["gold"]), confidence=max(p),
                       gold_probability=sum(p[i] for i, candidate in enumerate(ids) if candidate in target["gold"]))
            if item["dataset"] == "Who&When-Pro":
                actors = {public_actor(a).casefold() for a in target["gold_agents"]}
                arm["agent"] = int(public_actor(target["actors"][top]).casefold() in actors)
                arm["joint"] = int(top in target["joint"])
                assert arm["joint"] == arm["correct"] * arm["agent"]
            arms[model] = arm
        scored.append(dict(dataset=uid[0], qid=uid[1], panel=item["panel"], group=target["group"],
                           first=ids[0], last=ids[-1],
                           framework=target.get("framework"), gold=target["gold"], models=arms))
    return scored


def paired(rows, a, b, metric):
    strata = defaultdict(lambda: defaultdict(list))
    gains = losses = changes = 0
    for r in rows:
        left, right = r["models"][a], r["models"][b]
        diff = right[metric] - left[metric]
        gains += int(diff > 0)
        losses += int(diff < 0)
        changes += int(right["choice"] != left["choice"])
        strata[r["panel"]][r["group"]].append(diff)
    rng = np.random.default_rng(20261203)
    numerator, denominator = np.zeros(10000), np.zeros(10000)
    for groups in strata.values():
        values = list(groups.values())
        draw = rng.integers(len(values), size=(len(numerator), len(values)))
        numerator += np.array([sum(v) for v in values])[draw].sum(axis=1)
        denominator += np.array([len(v) for v in values])[draw].sum(axis=1)
    low, high = np.percentile(100 * numerator / denominator, [2.5, 97.5])
    return dict(dataset=rows[0]["dataset"], metric=metric, reference=a, model=b, n=len(rows),
                groups=sum(map(len, strata.values())), gains=gains, losses=losses, choice_changes=changes,
                delta_pp=round(100 * (gains - losses) / len(rows), 2), low_pp=round(low, 2), high_pp=round(high, 2))


def summarize(rows):
    summary, comparisons = [], []
    for ds in DATASETS:
        panel = [r for r in rows if r["dataset"] == ds]
        subgroups = {"all": panel}
        for r in panel:
            subgroups.setdefault(r["framework"] or r["panel"], []).append(r)
        for subgroup, group in subgroups.items():
            for model in MODELS:
                arms = [r["models"][model] for r in group]
                summary.append(dict(dataset=ds, subgroup=subgroup, model=model, n=len(arms),
                                    correct=sum(r["correct"] for r in arms),
                                    agent=sum(r["agent"] for r in arms) if ds == "Who&When-Pro" else "",
                                    joint=sum(r["joint"] for r in arms) if ds == "Who&When-Pro" else "",
                                    mean_confidence=round(np.mean([r["confidence"] for r in arms]), 5),
                                    mean_gold_mass=round(np.mean([r["gold_probability"] for r in arms]), 5)))
        metrics = ("correct", "agent", "joint") if ds == "Who&When-Pro" else ("correct",)
        for metric, (a, b) in itertools.product(metrics, itertools.combinations(MODELS, 2)):
            comparisons.append(paired(panel, a, b, metric))
    return summary, comparisons


def main():
    rows = collect()
    summary, comparisons = summarize(rows)
    dump_rows(OUT / "scored.jsonl", rows)
    save_csv(OUT / "summary.csv", summary)
    save_csv(OUT / "paired.csv", comparisons)
    who = [dict(r, models=dict(r["models"])) for r in rows if r["dataset"] == "Who&When-Pro"]
    position = []
    for r in who:
        for end in ("first", "last"):
            r["models"][end] = dict(choice=r[end], correct=int(r[end] in r["gold"]))
    for end, m in itertools.product(("first", "last"), MODELS):
        result = paired(who, end, m, "correct")
        result.update(rule_correct=sum(r["models"][end]["correct"] for r in who),
                      model_selected_position=sum(r["models"][m]["choice"] == r[end] for r in who))
        position.append(result)
    save_csv(OUT / "who_position.csv", position)
    for entry in summary:
        if entry["subgroup"] == "all":
            print(entry["dataset"], entry["model"], entry["correct"], "/", entry["n"])


if __name__ == "__main__":
    main()
