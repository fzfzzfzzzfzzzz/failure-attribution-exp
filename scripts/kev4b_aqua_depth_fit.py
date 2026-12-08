"""Fit equal-capacity native KEV readouts, then seal AQuA depth predictions before scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax
from scipy.stats import rankdata

import kev4b_aqua_depth_schedule as schedule
from kev4b_order_deletion_bits import block
from kev4b_probability_model import fit_listwise, gap
from kev4b_signal_design import dump, frozen, read, rowkey
from kev4b_three_design import sha


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/kev4b_aqua_depth_20261202.json"
STUDY = ROOT / "results/kev4b_aqua_depth_20261202"
OUT = STUDY / "scoring"
ARM_MAP = {"R":"reorder","D1":"single","D2":"double","D3":"pair"}
IDS = tuple("ABCDE")


def save(name, value):
    frozen(OUT/name,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())


def lock():
    OUT.mkdir(parents=True,exist_ok=True)
    files = [PLAN,Path(__file__),Path(schedule.__file__),Path(block.__code__.co_filename),
             Path(fit_listwise.__code__.co_filename)]
    save("plan_lock.json",{p.relative_to(ROOT).as_posix():sha(p) for p in files})


def validate_menus(row):
    expected = schedule.menus(*rowkey(row))
    original = row["original"]
    assert original["order"] == original["display"] == expected["original"] == list(IDS)
    hashes = [original["input_ids_sha256"]]
    for name, real in ((s,row[s]) for s in ARM_MAP.values()):
        assert len(real)==5 and [v["order"] for v in real]==expected[name]
        assert all(v["order"]==v["display"] and len(v["order"])==len(v["logits"]) for v in real)
        hashes.extend(v["input_ids_sha256"] for v in real)
    assert len(hashes)==len(set(hashes))==21
    for pos in range(5):
        assert {v["order"][pos] for v in row["reorder"]}==set(IDS)
    for a,b,c in zip(row["single"],row["double"],row["pair"],strict=True):
        assert set(c["order"]) < set(b["order"]) < set(a["order"])
        assert all(v["order"]==sorted(v["order"]) for v in [c,b,a])


def make_matrices(row):
    validate_menus(row)
    z = np.array(row["original"]["logits"])
    base = np.stack((log_softmax(z), -rankdata(-z), gap(z)),axis=1)
    out = {"P":base}
    for arm,key in ARM_MAP.items():
        out[arm] = np.column_stack((base,block(z,row[key])))
    assert all(np.isfinite(v).all() for v in out.values())
    return {arm:x-x.mean(axis=0) for arm,x in out.items()}


def prepare(part):
    audit = json.loads((STUDY/part/"bundle_audit.json").read_bytes())
    bundle_file = STUDY/f"{part}_bundles.jsonl"
    rows = read(bundle_file)
    public_file = STUDY/f"{part}_inputs.jsonl"
    public = read(public_file)
    assert list(map(rowkey,rows))==list(map(rowkey,public))
    assert all((r["split"],r["group"])==(s["split"],s["group"]) for r,s in zip(rows,public,strict=True))
    assert len(set(map(rowkey,rows))) == len(rows) == {"train":600,"test":1600}[part]
    assert audit["bundles_sha256"] == sha(bundle_file)
    return rows,[make_matrices(r) for r in rows]


def fit():
    lock()
    rows,matrices = prepare("train")
    path = STUDY/"train_labels.jsonl"
    key_rows = read(path)
    y_by_id = {rowkey(q):IDS.index(q["gold"][0]) for q in key_rows if len(q["gold"])==1}
    assert len(y_by_id)==len(key_rows)==len(rows) and set(y_by_id)==set(map(rowkey,rows))
    y = np.array([y_by_id[rowkey(r)] for r in rows])
    models = {arm:fit_listwise(np.stack([m[arm] for m in matrices]),y) for arm in matrices[0]}
    save("fits.json",{"n":len(rows),"models":models,"train_labels":sha(path),
         "train_bundles":sha(STUDY/"train_bundles.jsonl"),"lock":sha(OUT/"plan_lock.json")})


def predict():
    lock()
    fitted = json.loads((OUT/"fits.json").read_bytes())
    assert fitted["lock"]==sha(OUT/"plan_lock.json") and fitted["train_bundles"]==sha(STUDY/"train_bundles.jsonl")
    rows,matrices = prepare("test")
    train = read(STUDY/"train_inputs.jsonl")
    assert set(map(rowkey,train)).isdisjoint(map(rowkey,rows))
    assert {r["group"] for r in train}.isdisjoint(r["group"] for r in rows)
    assert sorted([sum(q["split"]==wave for q in rows) for wave in {r["split"] for r in rows}])==[800,800]
    probs = []
    for r,mats in zip(rows,matrices,strict=True):
        logs = {}
        for arm,m in mats.items():
            params = fitted["models"][arm]
            logs[arm] = log_softmax((m/params["scale"]) @ params["w"]).tolist()
        probs.append({**{k:r[k] for k in ("dataset","qid","group","split")},
                      "original_top":IDS[np.argmax(r["original"]["logits"])],"log_prob":logs})
    dest = OUT/"test_blind.jsonl"
    frozen(dest,dump(probs))
    save("test_manifest.json",{"n":len(probs),"predictions":sha(dest),"fit":sha(OUT/"fits.json"),
         "inputs":sha(STUDY/"test_inputs.jsonl"),"test_bundles":sha(STUDY/"test_bundles.jsonl"),
         "protocol_lock":sha(OUT/"plan_lock.json")})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["lock","fit","predict"])
    action=parser.parse_args().action
    {"lock":lock,"fit":fit,"predict":predict}[action]()
