"""Post hoc primary-source key checks and exact join to the external MMLU-Redux review."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import urllib.request
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from system_one_math_data import CACHE, OUT, ROOT, freeze, read_rows, sources


REV="372ea425445d51e1ba1188c56e5e893f8138621f"
REDUX={
    "abstract_algebra":"fe3b1b5aeb5a4a8542707fffb71011757e58102c963891723e72f85ed59e7360",
    "college_mathematics":"86d49192ad35f31bf9666ee194d43d3b852dd52f7463474e8b7b1d691e86cc37",
    "elementary_mathematics":"f4b986d25dd5b76c3dd5bbba6109f39c84caee7b604b97c01fe0d8cc25806cbe",
    "high_school_mathematics":"2b738b8cfeab0ded298c13a8dd5de316304148ddbf345134210a5b10cd748143",
    "high_school_statistics":"56b17e083f6a2a1603425108e84bace31a17003aa1a499d3feabbc14f5090ef5",
    "formal_logic":"9c1b0d50c4c871fe0e8e59d36b53e16f4e241fa6fdb21055336eac180273bb03",
}
CASES={
    "MMLU-elementary_mathematics/179/original":("−63","56","arithmetic","8 × (−7) × (−1) = 56"),
    "MMLU-elementary_mathematics/372/original":("309","421","arithmetic","365 + 56 = 421"),
    "TAL-SCQ5K-EN/48e913e971924d548e4b793c16e45a25/original":
        ("$7$ \\& $11$","$8$ \\& $13$","usual recurrence","1,1,2,3,5 follows the usual sum-of-last-two rule, giving 8,13."),
    "MMLU-abstract_algebra/7/original":("False, True","True, False","external review",
        "Kernel zero iff a ring homomorphism is injective; 1 belongs to Q but sqrt(2)*1 does not."),
}


def main():
    originals={r["item_id"]:r for r in read_rows(OUT/"core.jsonl") if r["variant"]=="original"}
    primary=sources();audit=[]
    for key,(source_gold,verified,kind,why) in CASES.items():
        q=originals[key]
        if q["benchmark"].startswith("MMLU-"):
            subject=q["benchmark"].removeprefix("MMLU-")
            raw=pq.read_table(primary[subject+".parquet"]).to_pylist()[int(key.split("/")[1])]
            assert q["question"]==raw["question"].strip() and q["choices"]==[s.strip() for s in raw["choices"]]
            answer=raw["answer"]
        else:
            raw=next(r for r in read_rows(primary["tal.jsonl"]) if r["queId"]==key.split("/")[1])
            assert q["question"]==raw["problem"].strip()
            assert q["choices"]==[o[0]["content"].strip() for o in raw["answer_option_list"]]
            answer=ord(raw["answer_value"])-ord("A")
        assert q["gold"]==answer and q["choices"][answer]==source_gold and verified in q["choices"]
        audit.append(dict(item_id=key,source_choice=source_gold,adjudicated_choice=verified,reason=why,kind=kind))
    sub=[]
    for subject,expected in REDUX.items():
        path=CACHE/("redux_"+subject+".arrow")
        url=f"https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0/resolve/{REV}/{subject}/data-00000-of-00001.arrow"
        if not path.exists():
            with urllib.request.urlopen(url,timeout=45) as response:
                data=response.read()
            if hashlib.sha256(data).hexdigest()!=expected:
                raise ValueError(f"Wrong MMLU-Redux download {subject}")
            path.write_bytes(data)
        data=path.read_bytes()
        assert hashlib.sha256(data).hexdigest()==expected
        external=ipc.open_stream(pa.py_buffer(data)).read_all().to_pylist()
        def identity(q,answer):
            return q["question"].strip(),tuple(c.strip() for c in q["choices"]),answer
        index={identity(r,r["answer"]):r for r in external}
        hits=[]
        for q in originals.values():
            if q["benchmark"]=="MMLU-"+subject and (r:=index.get(identity(q,q["gold"]))):
                hits.append(dict(item_id=q["item_id"],review=r["error_type"],reviewer_answer=r["correct_answer"]))
        sub.append(dict(subject=subject,url=url,sha256=expected,n=len(hits),counts=Counter(x["review"] for x in hits),
                        flagged=[x for x in hits if x["review"]!="ok"]))
    output=ROOT/"results/system_one_math_20261203/errors/posthoc_key_audit.json"
    freeze(output,dict(verified_against_primary= audit,external_revision=REV,external_overlap=sub))
    print(f"{len(audit)} primary-source records verified; {sum(s['n'] for s in sub)} external annotations joined")


if __name__=="__main__":
    main()
