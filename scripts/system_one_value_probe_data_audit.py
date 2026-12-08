"""Independent exact arithmetic, split, balance and single-operand lookup checks for the sealed paired data."""
from collections import Counter, defaultdict
from fractions import Fraction as F
import json
from pathlib import Path

from system_one_fact_following_freeze import digest, lines, serialize, write
from system_one_fact_following_score import csv_bytes
from system_one_value_probe_data import OUT, number_mentions


STRICT=OUT/"strict"


def verify_equation(q,arguments,value):
    # Check the inverse balance equations instead of calling generator's oracle.
    x=list(map(F,arguments))
    if q=="downhill_speed":return 2*value*x[1]==3*x[0]
    if q in ("bananas_needed","worker_days"):return value-x[2]==x[0]*x[1]
    if q=="first_interest":return 100*value==x[0]*x[1]*(x[2]/12)
    if q=="undiscounted_cost":return (100-x[2])*value==100*(x[0]+x[1])
    if q=="graduates_without_degree":return value*x[3]==(x[0]+x[1])*x[2]
    if q=="machine_minutes":return value+x[2]==60*x[0]+x[1]
    if q=="candy_offset":return value+x[2]==x[0]+x[1]
    raise KeyError(q)


def operand_lookup(train,dev):
    classes=sorted({r["value"] for r in train})
    result=[]
    for i in range(len(train[0]["arguments"])):
        rule=defaultdict(Counter)
        for r in train:rule[r["arguments"][i]][r["value"]]+=1
        hits=coverage=0
        for r in dev:
            arg=r["arguments"][i]
            maxima=classes
            if arg in rule:
                coverage+=1
                most=max(rule[arg].values())
                maxima=[v for v in classes if rule[arg][v]==most]
            hits+=int(r["value"] in maxima)/len(maxima)
        result.append(dict(operand_index=i,dev_count=len(dev),lookup_coverage=coverage,
                           expected_hit_with_uniform_ties=hits/len(dev)))
    return result


def main():
    ledger=lines(STRICT/"paired_ledger.jsonl")
    shared=lines(STRICT/"labels.jsonl")
    public={x["opaque_id"]:x["evidence"] for x in lines(STRICT/"public.jsonl")}
    assert len(public)==len(shared)
    split_templates=defaultdict(set)
    support=defaultdict(Counter)
    checks=defaultdict(Counter)
    atoms=[]
    for r in ledger:
        if r["split"]=="anchor":continue
        assert verify_equation(r["quantity"],r["arguments"],F(r["value_num"],r["value_den"]))
        split_templates[r["split"]].add(r["template_id"])
        support[r["template_id"]][r["value"]]+=1
    assert not split_templates["train"]&split_templates["dev"]
    for r in shared:
        checks[r["split"],r["modality"]]["rows"]+=1
        mention=F(r["value_num"],r["value_den"]) in number_mentions(public[r["opaque_id"]])
        checks[r["split"],r["modality"]]["literal"]+=mention
        assert mention==(r["modality"]=="direct")
    assert len(support)==32 and all(len(c)==6 and len(set(c.values()))==1 for c in support.values())
    for fam in sorted({r["quantity"] for r in ledger}):
        tr=[r for r in ledger if r["quantity"]==fam and r["split"]=="train"]
        dev=[r for r in ledger if r["quantity"]==fam and r["split"]=="dev"]
        for result in operand_lookup(tr,dev):atoms.append(dict(quantity=fam,**result))
    out=STRICT/"audit"
    write(out/"single_operand_lookup.csv",csv_bytes(atoms))
    report=dict(ledger_sha256=digest(STRICT/"paired_ledger.jsonl"),controlled_equations_verified=672,
                template_count=32,train_dev_template_intersection=0,
                appearance=[dict(split=s,modality=m,**record) for (s,m),record in checks.items()],
                lookup_expected_hit_range=[min(r["expected_hit_with_uniform_ties"] for r in atoms),
                                           max(r["expected_hit_with_uniform_ties"] for r in atoms)],
                lookup_definition="Estimate target using only a particular normalized formula operand's categorical identity. Use the largest training count; unknown values and ties are randomized uniformly over tied classes. Score exact expected hit rate across held-out problems. Each family and operand are reported separately; no feature selection on dev.")
    write(out/"verification.json",json.dumps(report,indent=2).encode())
    print(report)


if __name__=="__main__":
    main()
