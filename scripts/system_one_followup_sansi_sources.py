"""Attach source provenance or independently checked intermediate arithmetic to native items."""
from collections import defaultdict
from fractions import Fraction
import json
import operator
import csv
import re
import zipfile

import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from system_one_followup_sansi import DATA, OLD, OUT
from system_one_math_data import CACHE, ROOT, freeze, read_rows, sources, numeric, checksum
from system_one_math_key_audit import REDUX

OPS={"add":operator.add,"subtract":operator.sub,"divide":operator.truediv,"multiply":operator.mul,
     "max":max,"min":min,"negate":operator.neg,"square":lambda n:n*n}


def mathqa_check(q, row):
    # Exact rational operations. Unsupported notation or a different official endpoint => no assertion.
    numbers=[Fraction(x.replace(",","")) for x in re.findall(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?",q["Problem"])]
    values=[];refs=[];proofs=[]
    for op in q["linear_formula"].strip("|").split("|"):
        m=re.fullmatch(r"(\w+)\(([^()]*)\)",op.strip())
        if not m or m[1] not in OPS:
            return {}
        args=[];dependencies=[]
        try:
            for arg in m[2].split(","):
                if re.fullmatch(r"n\d+",arg): v=numbers[int(arg[1:])]
                elif re.fullmatch(r"#\d+",arg):
                    idx=int(arg[1:]);v=values[idx];dependencies.append(idx)
                elif re.fullmatch(r"const_\d+(?:_\d+)?",arg):
                    v=Fraction(arg[6:].replace("_","."))
                else: return {}
                args.append(v)
            value=OPS[m[1]](*args)
        except (IndexError,TypeError,ZeroDivisionError):
            return {}
        values.append(value);refs.append(dependencies);proofs.append(f"{op} [{', '.join(map(str,args))}] = {value}")
    if not values or values[-1] != numeric(row["choices"][row["gold"]]):
        return {}
    todo=list(refs[-1]); ancestors=set()
    while todo:
        i=todo.pop()
        if i not in ancestors: ancestors.add(i);todo.extend(refs[i])
    return {row["option_ids"][j]:[proofs[i] for i in sorted(ancestors) if values[i]==numeric(c)]
            for j,c in enumerate(row["choices"]) if j!=row["gold"] and any(values[i]==numeric(c) for i in ancestors)}


def main():
    paths=sources();raw={}
    mathqa=json.loads(zipfile.ZipFile(paths["mathqa.zip"]).read("test.json"))
    aqua=read_rows(paths["aqua_test_26b64ed.jsonl"])
    sat=read_rows(paths["sat.jsonl"]);tal={r["queId"]:r for r in read_rows(paths["tal.jsonl"])}
    mpro={str(r["question_id"]):r for r in pq.read_table(paths["mmlupro.parquet"]).to_pylist()}
    subset=read_rows(OLD)+read_rows(DATA/"sansi_validation.jsonl")
    extra={}
    for subject,expected in REDUX.items():
        file=CACHE/f"redux_{subject}.arrow";assert checksum(file)==expected
        for r in ipc.open_stream(file).read_all().to_pylist():
            identity=(f"MMLU-{subject}",r["question"].strip(),tuple(s.strip() for s in r["choices"]),r["answer"])
            extra[identity]=r
    flags={};notes=[]
    for row in subset:
        if row["group"]!="native_math" or row["variant"]!="original":continue
        key=row["item_id"];bench=row["benchmark"];idx=row["base_id"].split("/",1)[1]
        r=None;evidence={};verified=False
        if bench=="MathQA":
            r=mathqa[int(idx)];solution=r["Rationale"]; formula=r["linear_formula"]
            evidence=mathqa_check(r,row)
        elif bench=="AQuA-RAT":
            solution=aqua[int(idx)-1].get("rationale");formula=None
        elif bench=="SAT-Math":
            solution=(sat[int(idx)]["other"] or {}).get("solution");formula=None
        elif bench=="TAL-SCQ5K-EN":
            solution=tal[idx].get("answer_analysis");formula=None
        elif bench=="MMLU-Pro-Math":
            solution=mpro[idx].get("cot_content");formula=None
        else:solution=None;formula=None
        ext=extra.get((bench,row["question"],tuple(row["choices"]),row["gold"]))
        if ext:
            flags[key]=dict(review=ext["error_type"],reviewer_answer=ext["correct_answer"],reason=ext["potential_reason"])
        status="source_program_match" if evidence else "solution_unverified" if solution else "final_answer_only"
        notes.append(dict(item_id=key,question=row["question"],source_has_worked_solution=bool(solution),verified_options=evidence,status=status))
        raw[key]=dict(source=bench,question=row["question"],choices=row["choices"],published_gold=row["gold"],
                      solution=solution,formula=formula,has_solution=bool(solution),auto_evidence=evidence)
    manual=DATA/"sansi_native_manual.tsv"
    if manual.exists():
        index={r["item_id"]:r for r in notes}
        with manual.open(encoding="utf-8",newline="") as f:
            seen=set()
            for row in csv.DictReader(f,delimiter="\t"):
                key=row["base_id"]+"/original"
                assert key not in seen
                seen.add(key)
                n=index[key]
                for evidence in filter(None,row["matches"].split("||")):
                    slot,sep,proof=evidence.partition("=")
                    assert sep and slot in "ABCDEFGHIJ" and proof
                    n["verified_options"].setdefault(slot,[]).append(proof)
                n["status"]=row["status"]
                n["review_note"]=row["review"]
    OUT.mkdir(exist_ok=True,parents=True)
    freeze(OUT/"native_source_records.jsonl",[dict(item_id=k,**v) for k,v in raw.items()])
    freeze(OUT/"native_intermediate_annotations.jsonl",notes)
    freeze(OUT/"external_key_reviews.json",flags)


if __name__=="__main__":main()
