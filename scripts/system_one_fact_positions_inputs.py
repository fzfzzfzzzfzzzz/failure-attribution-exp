"""Export only the thirty opaque endpoints inherited from the fixed development protocol."""
from pathlib import Path
import json

from system_one_fact_following_freeze import ROOT, digest, lines, serialize, write


OLD = ROOT / "results/system_one_fact_following_20261203/design"
RUN = ROOT / "results/system_one_fact_positions_20261203"
PROTOCOL = ROOT / "configs/system_one_fact_positions_20261203.json"


def main():
    prev = json.loads((OLD/"freeze.json").read_bytes())["sha256"]
    for path in (OLD/"public.jsonl", OLD/"pairs.jsonl"):
        assert digest(path)==prev[path.relative_to(ROOT).as_posix()]
    pairs = [q for q in lines(OLD/"pairs.jsonl") if q["family"]=="explicit_intermediate"]
    assert sum(q["panel"]=="primary" for q in pairs)==12 and len(pairs)==15
    ids = {q[end+"_id"] for q in pairs for end in ("original","edited")}
    public = [q for q in lines(OLD/"public.jsonl") if q["opaque_id"] in ids]
    assert len(public)==len(ids)==30
    write(RUN/"design/public.jsonl", serialize(public))
    write(RUN/"design/pairs.jsonl", serialize(pairs))
    files=[RUN/"design/public.jsonl",RUN/"design/pairs.jsonl",PROTOCOL,Path(__file__).resolve()]
    manifest=dict(sha256={f.relative_to(ROOT).as_posix():digest(f) for f in files},
                  parent_pairs_sha256=digest(OLD/"pairs.jsonl"),parent_public_sha256=digest(OLD/"public.jsonl"),
                  n_primary=12,n_archive=3,endpoint_count=len(public))
    write(RUN/"design/input_freeze.json",json.dumps(manifest,indent=2).encode())
    print(digest(RUN/"design/public.jsonl"))


if __name__=="__main__":
    main()
