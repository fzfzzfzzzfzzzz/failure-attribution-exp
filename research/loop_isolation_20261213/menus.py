"""Real WW shortlists and a predetermined one-deletion stress test without labels."""
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent
D=H.parents[1]/"results/pruning_abcd_20261213/D/inputs.jsonl"
assert hashlib.sha256(D.read_bytes()).hexdigest()==json.loads((H/"frozen/protocol.json").read_bytes())["D"]
old={x["qid"]:x["short"] for x in map(json.loads,D.read_bytes().splitlines())}
data=[]
for r in map(json.loads,(H/"frozen/inputs.jsonl").read_bytes().splitlines()):
    if r["split"] not in ("ww","test","framework_holdout"): continue
    menus=dict(old.get(r["qid"],{}))
    order=list(r["menu"])
    to_drop=min(order,key=lambda x:hashlib.sha256((r["qid"]+"|"+x+"|20261213").encode()).digest())
    menus["drop_one"]=[x for x in order if x!=to_drop]
    data.append(dict(qid=r["qid"],menus=menus))
assert len(data)==545
(H/"frozen/remove.jsonl").write_bytes(b"".join((json.dumps(r)+"\n").encode() for r in data))
