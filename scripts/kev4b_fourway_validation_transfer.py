"""Transport unchanged CommonsenseQA single-deletion coefficients to archived validation menus."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax
from scipy.stats import rankdata

import kev4b_order_deletion_bits as main
from kev4b_signal_design import OLD, dump, frozen, read, rowkey
from kev4b_signal_newdata import words, shingles, similar
from kev4b_three_design import sha


OUT = main.OUT / "transfer"
ARCHIVE = main.ROOT / "results/kev_mcq_deletion"
SAMPLE = main.ROOT / "data/processed/kev_mcq_deletion/validation_sample.jsonl"
FIT = main.OUT / "single_fits.json"
BASE = ARCHIVE / "predictions.jsonl"
MOVE = ARCHIVE / "move_last.jsonl"
DATASETS = ("ARC-Challenge", "CommonsenseQA", "OpenBookQA")


def save(name, data):
    frozen(OUT / name, (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())


def item_key(row):
    return row["dataset"], row["id"]


def panel_inputs():
    # The historical files co-locate answerKey/gold with public information. Select
    # allowlisted fields here; neither the model nor the overlap filter receives a key.
    source = {item_key(r):(r["question"], [c["label"] for c in r["choices"]]) for r in read(SAMPLE)}
    base = {item_key(r):{k:r[k] for k in ("full","repeat","deleted","labels","state_sha256")} for r in read(BASE)
            if r["arm"] == "stem_only"}
    move = {item_key(r):{k:r[k] for k in ("anchor","moved")} for r in read(MOVE)}
    assert len(source) == 300 and source.keys() == base.keys() == move.keys()
    historic = [r for r in read(OLD/"inputs.jsonl") if r["dataset"] == "CommonsenseQA"]
    ids = {rowkey(r) for r in historic}
    assert len(ids) == len(historic) == 116
    known_stems = {words(r["evidence"]) for r in historic}
    known_grams = [shingles(s) for s in known_stems]
    rows = []
    numeric = {}
    excluded = {"three_choices":[], "training_id":[],"training_exact_stem":[],"training_near_stem":[]}
    for k, (stem, labels) in sorted(source.items()):
        if len(labels) not in (4,5):
            excluded["three_choices"].append(k)
            continue
        tokens = words(stem)
        if k in ids or tokens in known_stems or similar(shingles(tokens), known_grams):
            reason = "training_id" if k in ids else "training_exact_stem" if tokens in known_stems else "training_near_stem"
            excluded[reason].append(k)
            continue
        r,m = base[k],move[k]
        assert hashlib.sha256(stem.encode()).hexdigest() == r["state_sha256"]
        assert labels == r["labels"] == list(r["full"]["logits"])
        assert r["full"]["logits"] == r["repeat"]["logits"] == m["anchor"]["logits"]
        assert list(r["deleted"]) == labels and list(m["moved"]) == labels[:-1]
        pool = list(main.IDS[:len(labels)])
        assert labels in (pool, list("12345"[:len(labels)]))
        route = dict(zip(labels,pool,strict=True))
        if labels != pool:
            numeric[k[1]] = route
        def view(raw, expected):
            assert list(raw["logits"]) == expected
            return {"order":[route[s] for s in expected], "logits":[raw["logits"][s] for s in expected]}
        original = view(r["full"],labels)
        orders = [view(raw,[s for s in labels if s != j]+[j]) for j,raw in m["moved"].items()]
        deletions = [view(raw,[s for s in labels if s != j]) for j,raw in r["deleted"].items()]
        rows.append({"dataset":k[0],"qid":k[1],"group":k[1],"split":"validation","pool":pool,
                     "original":original,"orders":orders,"deletions":deletions})
    assert len(rows) == 298 and len({rowkey(r) for r in rows}) == len(rows)
    return rows, numeric, excluded


def features(r):
    ids = r["pool"]
    z = np.array(r["original"]["logits"])
    def block(menus):
        sums = np.zeros((len(ids),3))
        counts = np.zeros(len(ids))
        for v in menus:
            i = np.array([ids.index(a) for a in v["order"]])
            new = np.array(v["logits"])
            old = z[i]
            residual = (new-new.mean()) - (old-old.mean())
            shift = (rankdata(new) - rankdata(old))/(len(i)-1)
            sums[i] += np.column_stack((residual,np.abs(residual),shift))
            counts[i] += 1
        assert min(counts) == max(counts) and min(counts)>0
        return sums/counts[:,None]
    gaps = [z[i]-np.delete(z,i).max() for i in range(len(ids))]
    x = np.column_stack((log_softmax(z),-rankdata(-z),gaps,block(r["orders"]),block(r["deletions"])))
    x = x-x.mean(axis=0)
    if len(ids) == 5:
        np.testing.assert_allclose(x,main.matrix(r),atol=1e-13,rtol=1e-13)
    return x


def predict():
    OUT.mkdir(parents=True,exist_ok=True)
    rows,numeric,excluded = panel_inputs()
    model = json.loads(FIT.read_bytes())["CommonsenseQA"]
    assert model["train_n"] == 116
    out = []
    for r in rows:
        x = features(r)
        lp = {}
        for a,c in main.ARMS.items():
            f = model["arms"][a]
            lp[a] = log_softmax((x[:,c]/f["scale"])@f["w"]).tolist()
        out.append({**{k:r[k] for k in ("dataset","qid","split","group","pool")},
                    "original_top":r["pool"][np.argmax(r["original"]["logits"])],"log_prob":lp})
    frozen(OUT/"blind.jsonl",dump(out))
    metadata = json.loads((ARCHIVE/"inference_manifest.json").read_bytes())
    model_ref = json.loads((main.ROOT/"results/kev4b_probability_20261202/new/model.json").read_bytes())
    assert metadata["predictions_sha256"] == sha(BASE)
    for m in metadata["shards"]:
        assert m["weights_sha256"]==model_ref["weights"] and m["model_revision"]==model_ref["revision"]
        assert m["backbone_dtype"]=="torch.bfloat16" and m["head_dtype"]=="torch.float32"
    m_meta = json.loads((ARCHIVE/"move_last_metadata.json").read_bytes())
    for m in m_meta["shards"]:
        assert m["weights_sha256"] == model_ref["weights"] and m["model_revision"] == model_ref["revision"]
        assert m["data_sha256"] == sha(SAMPLE)
    audit = {"fit":"Frozen five-choice CommonsenseQA (116 items) fitted on the balanced full-order and single-deletion source. All test panels use the same coefficients and candidate-feature scaling.",
             "menus":"R moves each non-last option to the end with all other items in source order (K-1); D single deletion of every candidate in source order (K). Labels remain bound to the source text even when items move.",
             "hygiene":"Archived gold is physically co-located with raw scores. The prediction path selects public fields only, checks a matching full-score anchor on all three archive views, and writes blind.jsonl before the separate score reads keys. A change of R schedule, and on four-choice data K, is part of this transfer.",
             "numeric_label_renamings_after_inference":numeric,"excluded":excluded,
             "near_duplicate_check":"Compared every eligible stem with 116 actual training stems using normalized token equality and 4-word-shingle Jaccard >= 0.85.",
             "datasets":{d:sum(r["dataset"]==d for r in rows) for d in DATASETS},"raw_questions":300,
             "n":len(rows),"native_revision":model_ref["revision"],"weights":model_ref["weights"],
             "source_hashes":{p.relative_to(main.ROOT).as_posix():sha(p) for p in (SAMPLE,BASE,MOVE,FIT,OLD/"inputs.jsonl",Path(__file__),Path(main.__file__))},
             "blind_sha256":sha(OUT/"blind.jsonl")}
    save("audit.json",audit)


def score():
    audit = json.loads((OUT/"audit.json").read_bytes())
    assert sha(OUT/"blind.jsonl") == audit["blind_sha256"]
    assert all(sha(main.ROOT/k)==v for k,v in audit["source_hashes"].items())
    gold = {}
    for q in read(SAMPLE):
        order = [c["label"] for c in q["choices"]]
        gold[item_key(q)] = order.index(q["answerKey"])
    qs = read(OUT/"blind.jsonl")
    result = {ds:main.evaluate([q for q in qs if q["dataset"]==ds], gold,main.SPEC["seed"]+310+j)
              for j,ds in enumerate(DATASETS)}
    save("metrics.json",result)
    for ds, panel in result.items():
        print(ds,panel["original_wrong"],{k:v["correct"] for k,v in panel["arms"].items()})
        for contrast,s in panel["contrasts"].items():
            print(contrast, *[round(s[t]["mean"],5) for t in main.TERMS], np.round(s["total"]["ci95"],4))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("predict","score"))
    args=parser.parse_args()
    (predict if args.action=="predict" else score)()
