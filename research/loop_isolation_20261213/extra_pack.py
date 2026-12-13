"""Isolated long-trajectory transfer panel. Keep the main experiment unchanged."""
import hashlib,json,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE/"frozen"
EXTRA=HERE/"extra"
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
source=json.loads((BASE/"protocol.json").read_bytes())
assert sha(HERE/"extract.py")==source["extract"]
xs=[json.loads(r) for r in (EXTRA/"inputs.jsonl").read_bytes().splitlines()]
assert len(xs)==len({r["qid"] for r in xs})==18
for x in xs:
    assert set(x)=={"qid","state","question_id","instruction","menu","split"} and x["split"]=="extra"
    ids=re.findall(r"(?m)^(s\d{4}) \| .*?\n",x["state"])
    assert list(x["menu"])==[s for s in ids if s in x["menu"]]==sorted(x["menu"])
# Release old branch copies immediately after each concatenation. K is up to 128.
txt=(HERE/"extract.py").read_bytes()
needle=b"    return Prepared(tuple(order)"
assert txt.count(needle)==1
runner=EXTRA/"extract_long.py"
runner.write_bytes(txt.replace(needle,b"        a.clear()\n        b.clear()\n"+needle))
protocol=dict(inputs=sha(EXTRA/"inputs.jsonl"),extract=sha(runner),checkpoint=source["checkpoint"],
            counts={"extra":len(xs)},n=len(xs),parent=sha(BASE/"protocol.json"),
            purpose="Exploratory compressed Who&When complement, no retraining or model selection",
            implementation="Drop old tensors after torch.cat to reduce peak memory; otherwise unchanged from F.")
(EXTRA/"protocol.json").write_bytes((json.dumps(protocol,indent=2)+"\n").encode())
print(protocol["n"],[len(r["menu"]) for r in xs])
