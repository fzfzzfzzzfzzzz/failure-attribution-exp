"""Pin unlabelled D prompts to the four original KEV-4B selector panels."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "pruning_abcd_20261213/D"
SCALE = RES / "kev_scale_stability_20261203"
TREE = RES / "kev_menu_paired_20261201"
EXT = RES / "external_pruning_20261211"
HYB = RES / "hybrid_pruning_20261211"
DEP = RES / "kev_pruning_20261210"
PANELS = dict(dependency=DEP, hybrid=HYB/"hybrid", masprism_top3=EXT/"masprism", triage=EXT/"triage")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(r) for r in path.read_bytes().splitlines()]


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode())


def lines(path, records):
    path.write_bytes(b"".join((json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n").encode()
                              for r in records))


def assemble():
    hashes = {}
    def sealed(path, expected):
        hashes[path.relative_to(RES).as_posix()] = digest(path)
        assert digest(path) == expected, path
        return rows(path)
    protocol = read(SCALE/"manifest.json")
    qs = {q["qid"]: q for q in sealed(SCALE/"questions.jsonl", protocol["questions_sha256"])
          if q["dataset"] == "Who&When"}
    gold = {r["qid"]: r["gold"] for r in sealed(SCALE/"labels.jsonl", protocol["labels_sha256"])
            if r["dataset"] == "Who&When"}
    inputs = {r["id"]: r for r in sealed(TREE/"inputs.jsonl", read(TREE/"freeze.json")["inputs_sha256"])
              if r["dataset"] == "Who&When"}
    assert len(qs) == 134 and qs.keys() == gold.keys() == inputs.keys()
    used = {q:{} for q in qs}
    for method, path in PANELS.items():
        meta = read(path / ("panels_manifest.json" if path == DEP else "manifest.json"))
        assert meta["original_questions_sha256" if path == DEP else "archive_questions_sha256"] == protocol["questions_sha256"]
        for row in sealed(path/"panels.jsonl", meta["panels_sha256"]):
            if row["arm"] != method or row["model"] != "Kev-4B":
                continue
            key, order = row["qid"], row["order"]
            full = [c["id"] for c in qs[key]["candidates"]]
            assert row["dataset"] == qs[key]["dataset"] and row["group"] == qs[key]["group"]
            assert full == row["original_order"] and order and order == [i for i in full if i in order]
            assert method not in used[key]
            used[key][method] = order
    historical = {}
    for path in (EXT/"analysis/paired.csv", HYB/"analysis/paired.csv"):
        hashes[path.relative_to(RES).as_posix()] = digest(path)
        with path.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                k = r["qid"], r["arm"]
                if r["model"] == "Kev-4B" and r["arm"] in PANELS:
                    assert k not in historical
                    assert used[k[0]][k[1]] == json.loads(r["order"])
                    assert gold[k[0]] == json.loads(r["gold"])
                    historical[k] = [r["a"],r["b"],r["c"]]
    assert len(historical) == len(qs)*len(PANELS)
    data, labels = [], []
    for qid,q in qs.items():
        i = inputs[qid]
        assert list(used[qid]) == list(PANELS)
        assert q["evidence"] == i["state"] and q["instruction"] == i["instruction"] and q["question_id"] == i["question_id"]
        assert [(c["id"], c["text"]) for c in q["candidates"]] == list(i["menu"].items())
        g, = gold[qid]
        assert g in i["menu"]
        data.append(dict(qid=qid, state=q["evidence"], question_id=q["question_id"], instruction=q["instruction"],
                         menu=i["menu"], short=used[qid]))
        labels.append(dict(qid=qid, group=q["group"], gold=g, historical={a:historical[qid,a] for a in PANELS}))
    return data, labels, hashes


if __name__ == "__main__":
    data, labels, hashes = assemble()
    OUT.mkdir(exist_ok=True, parents=True)
    lines(OUT/"inputs.jsonl",data)
    lines(OUT/"labels.jsonl",labels)
    summary = dict(n=len(data), groups=len({l["group"] for l in labels}),
                   selectors={a:dict(Counter(len(r["short"][a]) for r in data)) for a in PANELS},
                   inputs_sha256=digest(OUT/"inputs.jsonl"), labels_sha256=digest(OUT/"labels.jsonl"), sources=hashes)
    save(OUT/"freeze.json",summary)
    print(summary)
