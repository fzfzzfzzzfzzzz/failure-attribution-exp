"""Verify native trial identities, causal positions, raw scores and independent held-out perturbations."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/system_one_recovery_20261202"
OUT = RUN / "native"


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def key(r):
    return r["dataset"], r["qid"]


def max_diff(a, b):
    assert a.keys() == b.keys()
    return max(abs(a[k] - b[k]) for k in a)


def transitions(trials):
    counts = Counter((k,m) for k,m,s in trials)
    fixed, harmed = counts[False,True], counts[True,False]
    n = len(trials)
    return dict(menus=n, correct=counts[True,True]+fixed, stable_choices=sum(s for _,_,s in trials),
                W2C=[fixed, fixed+counts[False,False]], C2W=[harmed,harmed+counts[True,True]],
                net_accuracy_gain=(fixed-harmed)/n if n else None)


def main():
    meta = json.loads((OUT/"metadata.json").read_text(encoding="utf8"))
    assert all(sha256((OUT/name).read_bytes()).hexdigest() == h for name,h in meta["files_sha256"].items())
    inputs = {key(r):r for r in lines(RUN/"panel.jsonl")}
    labels = {key(r):set(r["gold"]) for r in lines(RUN/"panel_labels.jsonl")}
    assert inputs.keys() == labels.keys()
    by = defaultdict(dict)
    for r in lines(OUT/"predictions.jsonl"):
        assert r["split"] == inputs[key(r)]["split"]
        assert r["method"] not in by[key(r)]
        by[key(r)][r["method"]] = r
        assert r["prediction"] == max(r["logits"],key=r["logits"].get)
        assert r["order"] == list(r["logits"]) == list(r["probabilities"])
        assert abs(sum(r["probabilities"].values())-1) < 1e-10
    assert by.keys() == inputs.keys()
    # The archive contains selected calibration-source originals. No historical test files are opened.
    archive = {key(r):r["original"] for r in lines(ROOT/"results/kev4b_aqua_depth_20261202/train_bundles.jsonl")}
    contrasts = defaultdict(list)
    physical = defaultdict(list)
    perturb = defaultdict(list)
    for uid, rows in by.items():
        q = inputs[uid]
        ds, split = q["dataset"],q["split"]
        base = rows["E0"]
        order = [c["id"] for c in q["candidates"]]
        assert base["order"] == order and base["forwards"] == 2 and base["requests"] == 1
        expected = {"E0","E6","B1_0","A1_separate","A1_shared","A2_shared","E0_reverse","E0_shuffle"}
        expected |= {f"B1_{f}_{n}" for n in (1,4,16) for f in ("period","newline")}
        expected |= {"E0_drop_"+c for c in order}
        assert set(rows) == expected
        if ds == "AQuA-RAT":
            prior = archive[uid]
            assert prior["tokens"]==base["encoded_tokens"] and prior["order"]==order
            prior_z = dict(zip(order, prior["logits"], strict=True))
            contrasts["archived_native_vs_E0"].append((max_diff(prior_z,base["logits"]),
                                                    max(prior_z,key=prior_z.get)==base["prediction"]))
        for pair in [("E0","B1_0"),("A1_shared","A1_separate")]:
            a,b = (rows[m] for m in pair)
            contrasts["_vs_".join(pair)].append((max_diff(a["logits"],b["logits"]),
                                                  a["prediction"]==b["prediction"]))
        for m,r in rows.items():
            physical[m if not m.startswith("E0_drop_") else "E0_drop"].append(r)
            if m.startswith("B1"):
                n = int(m.split("_")[-1])
                assert r["forwards"] == r["serial_steps"] == 1
                assert r["opt_idx"] == base["opt_idx"] and r["decide_idx"] == [base["decide_idx"][0]+n]
                assert r["encoded_tokens"] == base["encoded_tokens"]+n == r["input_tokens"]
                assert r["ids_sha256"] == base["ids_sha256"] if n == 0 else r["ids_sha256"] != base["ids_sha256"]
            if m in ("A1_shared","A2_shared"):
                branches = len(order) * (3 if m == "A2_shared" else 1)
                assert r["requests"] == 1 and r["forwards"] >= 2
                assert sum(b for b,_ in r["forward_shapes"][1:]) == branches
            if m == "A1_separate":
                assert r["requests"] == len(order) and r["forwards"] == 2*len(order)
            if m == "E6":
                assert r["forwards"] == 1+len(order) and r["serial_steps"] == 2+len(order)
                assert r["ids_sha256"] == base["ids_sha256"]
            if m.startswith("E0_drop_"):
                removed = m.removeprefix("E0_drop_")
                assert r["order"] == [c for c in order if c!=removed]
                if removed in labels[uid]:
                    continue
                arm = "delete_incorrect"
            elif m in ("E0_reverse","E0_shuffle"):
                assert sorted(order) == sorted(r["order"]) and r["order"] != order
                arm = m.removeprefix("E0_")
            else:
                continue
            observation = (base["prediction"] in labels[uid], r["prediction"] in labels[uid],
                           r["prediction"] == base["prediction"])
            for ds_bucket in (ds, "ALL"):
                perturb[split,ds_bucket,arm].append(observation)
    smoke = lines(OUT/"known.jsonl")
    assert len({tuple(r["logits"].items()) for r in smoke if r["method"]=="E0"}) == 1
    assert len({r["supplied_evidence_tokens"] for r in smoke if r["method"].startswith("E5")}) == 1
    iso = json.loads((OUT/"isolation.json").read_text(encoding="utf8"))
    unaffected = max(abs(d) for k,d in iso["delta"].items() if k!=iso["changed_candidate"])
    audit = dict(questions=len(by), raw_records=sum(map(len,by.values())),
                 artifact_sha256=meta["files_sha256"], comparisons={k:dict(n=len(values),
                 same_prediction=sum(s for _,s in values), max_abs_logit_delta=max(x for x,_ in values),
                 median_max_abs_logit_delta=statistics.median(x for x,_ in values)) for k,values in contrasts.items()},
                 changed_branch_delta=iso["delta"][iso["changed_candidate"]],
                 unchanged_branches_max_abs_logit_delta=unaffected,
                 intervention_robustness={" / ".join(k):transitions(v) for k,v in sorted(perturb.items())},
                 efficiency={k:dict(n=len(v), backbone_forwards=sum(r["forwards"] for r in v),
                      requests=sum(r["requests"] for r in v), median_seconds=statistics.median(r["seconds"] for r in v),
                      total_seconds=sum(r["seconds"] for r in v), max_peak_mib=max(r["peak_memory_mib"] for r in v),
                      median_input_tokens=statistics.median(r["input_tokens"] for r in v)) for k,v in physical.items()},
                 cost_scope="Fresh model-resident single-item synchronized tokenization, inference, Python scoring. Raw S1 tree counts prefix plus K root-to-leaf calls plus a manually executed final layer stack. Shared question branch row padding charged.")
    dest=OUT/"audit.json"
    raw=json.dumps(audit,ensure_ascii=False,indent=2)+"\n"
    if dest.exists():
        assert dest.read_text(encoding="utf8") == raw
    else:
        with dest.open("x",encoding="utf8") as f: f.write(raw)
    print(json.dumps(audit["comparisons"]))


if __name__ == "__main__":
    main()
