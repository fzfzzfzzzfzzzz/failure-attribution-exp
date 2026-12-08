"""Freeze public-only register programs and separately checked supervised targets."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from kev_menu_paired_prepare import freeze_rows, read_rows
from system_one_panel import INSTRUCTION, ROOT, choice_row

OUT = ROOT/"results/system_one_d123_20261202"
OLD = ROOT/"results/system_one_recovery_20261202"
SEED = "kev-d123-register-v1"
TARGETS = [1,4,7]
NAMES = "ABCDEFGHJKLMNPQRTUVWXYZ"


def h(*values):
    return hashlib.sha256("|".join(map(str,(SEED,*values))).encode()).hexdigest()


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(lines):
    return ("Each register contains a digit from 0 to 9. Evaluate the following assignments.\n"
            +"\n".join(lines)+"\nWhat is the value of "+lines[-1][0]+"?")


def execute(lines):
    """Independent interpreter working only from public text."""
    dest, literal=re.fullmatch(r"([A-Z]) = (\d)\.",lines[0]).groups()
    values={dest:int(literal)}
    variables=[dest]
    graph, ops, trace=[],[],[int(literal)]
    for line in lines[1:]:
        dest,parent,op,n=re.fullmatch(r"([A-Z]) = \(([A-Z]) ([-+*]) (\d)\) mod 10\.",line).groups()
        assert dest not in values and parent in values
        graph.append(variables.index(parent))
        a=values[parent]; b=int(n)
        value={"+":a+b,"-":a-b,"*":a*b}[op]%10
        variables.append(dest); values[dest]=value; ops.append(op); trace.append(value)
    path=[]; pos=8
    while pos:
        path.append(pos); pos=graph[pos-1]
    return trace, tuple(zip(graph,ops)),list(reversed(path))


def generate(split, depth, i, attempt, answer, slot):
    rng=random.Random(h(split,depth,i,attempt))
    names=rng.sample(list(NAMES),9)
    chain=sorted(rng.sample(range(1,8),depth-1))+[8]
    parents=dict(zip(chain,[0,*chain[:-1]]))
    symbols=rng.choices("+-*",k=8)
    if split=="ood":
        j=rng.randrange(depth-1)
        for p in chain[j:j+2]:
            symbols[p-1]="*"
    else:
        for prev,cur in zip(chain,chain[1:]):
            if symbols[prev-1]==symbols[cur-1]=="*":
                symbols[cur-1]=rng.choice("+-")
    equations=[]; affine=[(1,0)]
    for idx,op in enumerate(symbols,1):
        parent=parents[idx] if idx in parents else rng.randrange(idx)
        n=rng.choice((3,7,9)) if op=="*" else rng.randint(1,9)
        a,b=affine[parent]
        mult,shift=(n,0) if op=="*" else (1,n if op=="+" else -n)
        affine.append(((a*mult)%10,(b*mult+shift)%10))
        equations.append(f"{names[idx]} = ({names[parent]} {op} {n}) mod 10.")
    a,b=affine[-1]; first=((answer-b)*pow(a,-1,10))%10
    lines=[f"{names[0]} = {first}.",*equations]
    trace,sig,path=execute(lines)
    assert trace==[(a*first+b)%10 for a,b in affine] and trace[-1]==answer and path==chain
    chain_ops=[sig[k-1][1] for k in path]
    assert ("**" in "".join(chain_ops))==(split=="ood")
    options=rng.sample([n for n in range(10) if n!=answer],4)
    options.insert(slot,answer)
    cand=[dict(id=key,text=str(v)) for key,v in zip("ABCDE",options)]
    qid="r10-"+h(split,depth,i,attempt)[:16]
    q=choice_row("RegisterMod10-D123",qid,render(lines),cand,qid,"procedural")
    q.update(split=split,base_id=qid,variant="original",depth=depth,operation_lines=lines)
    lab=dict(dataset=q["dataset"],qid=qid,base_id=qid,gold=[cand[slot]["id"]],
             state_values=[trace[t] for t in TARGETS],state_op_indices=TARGETS,final_value=answer,
             ancestor_of_final=[t in path for t in TARGETS],path=path,
             program_signature=h(sig),operation_counts=dict(Counter(symbols)),generator_attempt=attempt)
    return q,lab,sig


def save_part(name,pairs):
    freeze_rows(OUT/f"{name}.jsonl",[q for q,_ in pairs])
    freeze_rows(OUT/"labels"/f"{name}.jsonl",[l for _,l in pairs])


def variants(pairs,split):
    result=[]
    for depth in [1,2,4,8]:
        subset=sorted(((q,l) for q,l in pairs if q["depth"]==depth),key=lambda p:h("variants",p[0]["qid"]))[:5]
        for q,label in subset:
            for kind in ["rename","permute","drop"]:
                v=dict(q, variant=kind, qid=q["qid"]+"~"+kind)
                if kind=="rename":
                    names=[line[0] for line in q["operation_lines"]]
                    table=str.maketrans(dict(zip(names,names[1:]+names[:1])))
                    v["operation_lines"]=[line.translate(table) for line in q["operation_lines"]]
                    assert execute(v["operation_lines"])==execute(q["operation_lines"])
                    v["evidence"]=render(v["operation_lines"])
                elif kind=="permute":
                    v["candidates"]=list(reversed(q["candidates"]))
                else:
                    wrong=[c for c in q["candidates"] if c["id"] not in label["gold"]]
                    remove=min(wrong,key=lambda c:h(q["qid"],c["id"]))["id"]
                    v["candidates"]=[c for c in q["candidates"] if c["id"]!=remove]
                result.append((v,dict(label,qid=v["qid"])))
    save_part("variants_"+split,result)


def main():
    (OUT/"labels").mkdir(parents=True,exist_ok=True)
    seen=set()
    for name in ("train","panel"):
        for q in read_rows(OLD/f"{name}.jsonl"):
            if q["dataset"]=="RegisterMod10":
                seen.add(execute(q["evidence"].splitlines()[1:10])[1])
    old=len(seen); summaries={}
    for split,count,depths in [("train",240,[1,2,4,8]),("dev",32,[1,2,4,8]),
                               ("confirm",64,[1,2,4,8]),("ood",48,[2,4,8])]:
        pairs=[]
        for depth in depths:
            rng=random.Random(h("schedule",split,depth))
            answers=[i%10 for i in range(count)]; slots=[i%5 for i in range(count)]
            rng.shuffle(answers);rng.shuffle(slots)
            for i,(answer,slot) in enumerate(zip(answers,slots)):
                for attempt in range(10000):
                    q,lab,sig=generate(split,depth,i,attempt,answer,slot)
                    if sig not in seen:
                        break
                else:
                    raise RuntimeError("Could not draw unique program graph and operator sequence")
                seen.add(sig);pairs.append((q,lab))
        pairs.sort(key=lambda p:h("display",p[0]["qid"]))
        save_part(split,pairs)
        summaries[split]=dict(n=len(pairs),depths=dict(Counter(q["depth"] for q,_ in pairs)),
            generator_rejections=sum(l["generator_attempt"] for _,l in pairs),public_sha256=checksum(OUT/f"{split}.jsonl"),
            labels_sha256=checksum(OUT/"labels"/f"{split}.jsonl"))
        if split in ("dev","confirm"):
            variants(pairs,split)
    freeze_rows(OUT/"program_manifest.json",[dict(seed=SEED,parts=summaries,old_graphs_blocked=old,
        structure="All sampled base programs have distinct ordered (parent-index, operator) sequences, ignoring digits and register names. "
        "OOD has adjacent multiplication on the final dependency path; IID never does. All coefficients are units mod 10. "
        "The expressions permit affine simplification. Fixed 8 operations/9 register assignments, 5 choices before perturbation.",
        targets="Operation 1, 4, 7 in chronological order; independent of candidate, correctness and path membership. "
        "Some targets are off the queried dependency path. Final register 8 is never included in state supervision.",
        script_sha256=checksum(__file__))])
    print(summaries)


if __name__=="__main__":
    main()
