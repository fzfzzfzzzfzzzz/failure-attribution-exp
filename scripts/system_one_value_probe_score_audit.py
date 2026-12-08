"""Independently audit numerical probe scoring, with a question-vs-equation weighting sensitivity."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
from threadpoolctl import threadpool_limits
import torch


BASE = Path(__file__).resolve().parents[1] / "results/system_one_value_probe_20261203"
SEEDS = ("shuffle101", "shuffle211", "shuffle307")
NAMES = ("true", *SEEDS, "constant")


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equation(q, args):
    values = tuple(map(Fraction, args))
    if q == "first_interest":
        return tuple(sorted(values))
    if q in ("worker_days", "bananas_needed", "candy_offset", "graduates_without_degree", "undiscounted_cost"):
        return (*sorted(values[:2]), *values[2:])
    return values


def main():
    data = BASE / "data/strict"
    score = BASE / "analysis"
    fit = BASE / "fit"
    source = {p.name: digest(p) for p in (data/"all_labels.jsonl", data/"paired_ledger.jsonl",
              score/"predictions.jsonl", score/"stability.csv", fit/"training_label_assignments.jsonl",
              fit/"weights.npz", BASE/"online_strict/features.pt")}
    verdict = json.loads((score / "verification.json").read_bytes())
    assert verdict["inputs"]["labels"] == source["all_labels.jsonl"]
    assert verdict["inputs"]["features"] == source["features.pt"]
    labels = rows(data/"all_labels.jsonl")
    index = {r["opaque_id"]: r for r in labels}
    ledger = {r["pair_id"]: r for r in rows(data/"paired_ledger.jsonl") if r["split"] == "dev"}
    training = defaultdict(list)
    all_support = defaultdict(set)
    for r in labels:
        if r["split"] == "train" and r["modality"] == "direct":
            training[r["quantity"],r["template_id"]].append(r)
            all_support[r["quantity"]].add(r["value"])
    recorded = {r["pair_id"]: r for r in rows(fit / "training_label_assignments.jsonl")}
    total_assignments = 0
    for (quantity, template), group in training.items():
        group.sort(key=lambda r:r["pair_id"])
        gold = [r["value"] for r in group]
        assert len(group) == 30 and all(n == 5 for n in Counter(gold).values())
        for s in SEEDS:
            payload = json.dumps([quantity, template, s], separators=(",", ":")).encode()
            seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
            ids = np.random.default_rng(seed).permutation(len(group))
            assert Counter(gold[j] for j in ids) == Counter(gold)
            for j, row in enumerate(group):
                saved = recorded[row["pair_id"]]
                assert saved["true"] == row["value"] and saved[s] == gold[ids[j]]
                total_assignments += 1
    assert total_assignments == 1440
    models = {r["model_id"]: r for r in rows(fit / "models.jsonl")}
    weights = np.load(fit / "weights.npz")
    features = torch.load(BASE/"online_strict/features.pt", weights_only=True, map_location="cpu")
    with (score / "stability.csv").open(encoding="utf8",newline="") as f:
        old = {(r["quantity"],r["eval_modality"]):r for r in csv.DictReader(f) if r["primary"] == "True"}
    grouped = defaultdict(list)
    max_prediction_error = 0.
    for r in rows(score / "predictions.jsonl"):
        if r["split"] != "dev" or r["representation"] != "last24" or r["train_modality"] != r["modality"]:
            continue
        q, m, i = r["quantity"], r["modality"], r["opaque_id"]
        lab, problem, model = index[i], ledger[r["pair_id"]], models[r["model_id"]]
        assert all(r[k] == lab[k] for k in ("quantity","pair_id","value","template_id","modality","split"))
        assert Fraction(lab["value_num"], lab["value_den"]) == Fraction(problem["value_num"], problem["value_den"])
        assert abs(lab["value_num"]/lab["value_den"] - r["value"]) <= 1e-12
        assert (model["quantity"],model["train_modality"],model["representation"]) == (q,m,"last24")
        assert all(index[k]["split"] == "train" and index[k]["modality"] == m for k in model["training_ids"])
        support = sorted(all_support[q])
        assert support == model["support"]
        x = np.asarray(features[i]["last24"].float().numpy(),dtype=np.float64)
        x /= np.sqrt(x @ x / len(x))
        estimates = x @ weights[r["model_id"]+"_weights"] + weights[r["model_id"]+"_intercepts"]
        estimates = list(estimates) + [statistics.mean(index[k]["value"] for k in model["training_ids"])]
        group = dict(id=i, pair=r["pair_id"], template=r["template_id"], canonical=equation(q,problem["arguments"]))
        for name,z in zip(NAMES, estimates,strict=True):
            point = r["outputs"][name]
            max_prediction_error = max(max_prediction_error, abs(z-point["continuous"]))
            assert abs(z-point["continuous"]) < 1e-8
            decoded = min(support, key=lambda v:(abs(point["continuous"]-v),v))
            hit = decoded == r["value"]
            error = abs(point["continuous"]-r["value"])
            assert point["hit"] == hit and point["decoded"] == decoded and point["mae"] == error
            group[name] = (int(hit),error)
        group["gain"] = statistics.mean(group[s][1] for s in SEEDS) - group["true"][1]
        grouped[q,m].append(group)
    narrative, counts = [], defaultdict(list)
    for (q,m), group in sorted(grouped.items()):
        group.sort(key=lambda r:r["pair"])
        assert len(group) == 24
        bank = defaultdict(list)
        for r in group:
            bank[r["canonical"]].append(r)
        def balanced(getter):
            return statistics.mean(statistics.mean(getter(r) for r in instances) for instances in bank.values())
        templates = sorted({r["template"] for r in group})
        assert len(templates) == 2
        templated = {}
        draws, rng = [], np.random.default_rng(20261203)
        for t in templates:
            ids = [j for j,x in enumerate(group) if x["template"] == t]
            assert len(ids) == 12
            templated[t] = dict(denominator=len(ids), hits={n: sum(group[j][n][0] for j in ids) for n in NAMES})
            draws.append(rng.choice(ids, size=(10000, len(ids))))
        gain = np.asarray([r["gain"] for r in group])
        ci = np.quantile(gain[np.concatenate(draws,axis=1)].mean(1), [.025,.975]).tolist()
        hits = {n: sum(r[n][0] for r in group) for n in NAMES}
        mae = {n: statistics.mean(r[n][1] for r in group) for n in NAMES}
        beats = all(v["hits"]["true"] > v["hits"]["constant"] for v in templated.values())
        ok = hits["true"] >= 12 and beats and ci[0]>0
        previous = old[q,m]
        assert (ok, beats) == (previous["stable"] == "True", previous["all_templates_above_constant"] == "True")
        assert abs(ci[0]-float(previous["continuous_mae_gain_ci_low"])) < 1e-9
        unit_sd = statistics.pstdev(sorted(all_support[q]))
        equalized_hit = balanced(lambda r:r["true"][0])
        equalized_gain = balanced(lambda r:r["gain"])
        metrics = dict(quantity=q, modality=m, n_dev_texts=len(group), n_canonical_equations=len(bank), hits=hits,
                       mae=mae, templates=templated, actual_mae_gain_vs_shuffle=float(gain.mean()),
                       mae_gain_paired_95=ci, both_templates_above_constant=beats, stable=ok,
                       canonical_equation_weighted_hit=equalized_hit, canonical_equation_weighted_mae_gain=equalized_gain,
                       difference_hit_vs_text_weight=equalized_hit-hits["true"]/24,
                       difference_mae_gain_vs_text_weight=equalized_gain-float(gain.mean()),
                       normalized_equation_weighted_mae_gain=equalized_gain/unit_sd,
                       normalized_text_weighted_mae_gain=float(gain.mean())/unit_sd)
        narrative.append(metrics)
        counts[m].append(metrics)
    assert len(narrative) == 16
    macro = {}
    for m, records in counts.items():
        assert sum(x["n_canonical_equations"] for x in records) == 189
        macro[m] = dict(texts=sum(x["n_dev_texts"] for x in records),
                        within_family_unique_equations=sum(x["n_canonical_equations"] for x in records),
                        stable_quantities=sum(x["stable"] for x in records),
                        equally_weighted_quantities_text_hit=statistics.mean(x["hits"]["true"]/24 for x in records),
                        equally_weighted_quantities_equation_hit=statistics.mean(x["canonical_equation_weighted_hit"] for x in records),
                        equally_weighted_quantities_text_norm_gain=statistics.mean(x["normalized_text_weighted_mae_gain"] for x in records),
                        equally_weighted_quantities_equation_norm_gain=statistics.mean(x["normalized_equation_weighted_mae_gain"] for x in records))
    report = dict(input_hashes=source, primary_probe_weights_replayed=16, primary_rows_reconstructed=384,
                  shuffled_assignments_regenerated=total_assignments, max_replayed_prediction_abs_error=max_prediction_error,
                  text_weight_uses="24 distinct text instances in each family, 12 for each held-out surface template.",
                  equation_weight_uses="Equal weight to each canonical arithmetic expression within each quantity, then "
                                       "mean over its text instances. Identical expressions across quantities remain separate. "
                                       "Gain equals mean shuffled absolute error minus true-probe absolute error.",
                  primary=narrative, macro=macro)
    out = BASE/"audit/score_verification.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    content=(json.dumps(report,ensure_ascii=False,indent=2)+"\n").encode()
    if out.exists():
        assert out.read_bytes()==content
    else:
        with out.open("xb") as f:f.write(content)
    print(json.dumps(macro))
    for r in narrative:
        if r["n_canonical_equations"]!=24:
            print(r["quantity"],r["modality"],r["n_canonical_equations"],r["hits"]["true"],r["canonical_equation_weighted_hit"],
                  r["actual_mae_gain_vs_shuffle"],r["canonical_equation_weighted_mae_gain"])


if __name__ == "__main__":
    with threadpool_limits(1): main()
