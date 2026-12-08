"""Independent item-level replay of frozen math menus and Oracle boundaries."""
import argparse
import hashlib
import json
import operator
import re
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ATTACHMENT = "\nIntermediate state:\n"
OPS = {"+":operator.add, "-":operator.sub, "*":operator.mul}


def program(text):
    nodes = {}
    levels = {}
    for line in text.splitlines():
        if m := re.fullmatch(r"([A-Z]) = ([0-9])\.",line):
            dest, val = m.groups()
            nodes[dest] = (None, int(val), None)
            levels[dest] = 0
        elif m := re.fullmatch(r"([A-Z]) = \(([A-Z]) ([+*-]) ([A-Z0-9])\) mod 10\.",line):
            dest, left, op, right = m.groups()
            if dest in nodes:
                raise ValueError(f"Expected single assignment per register: {line}")
            right = int(right) if right.isdigit() else right
            levels[dest] = 1 + max(levels.get(right,-1),levels[left])
            nodes[dest] = (op,left,right)
    q = re.search(r"What is the value of ([A-Z])\?",text)
    if q is None or not nodes:
        raise ValueError("Malformed program/question")
    return nodes,levels,q[1]


def execute(nodes, levels, cut, state):
    values = dict(state)
    for dest,(op,left,right) in nodes.items():
        if levels[dest] <= cut:
            continue
        if op is None:
            values[dest] = left
        else:
            values[dest] = OPS[op](values[left],values[right] if isinstance(right,str) else right) % 10
    return values


def inspect_panel(rows,tok):
    groups = defaultdict(dict)
    for r in rows:
        if r["group"]=="controlled":
            cell = groups[r["base_id"]]
            key = (r["variant"],r.get("cut",0))
            assert key not in cell
            cell[key]=r
        elif r["group"]=="converted_math":
            assert len({Fraction(x) for x in r["choices"]})==len(r["choices"])
            assert r["distractor_origin"][r["gold"]]=="gold"
            assert r["distractor_origin"].count("gold")==1
    c=Counter()
    for cell in groups.values():
        base=cell["original",0]
        nodes,levels,query=program(base["question"])
        full=execute(nodes,levels,-1,{})
        frontier_values=set()
        pending=[query]
        while pending:
            op,left,right=nodes[pending.pop()]
            if op:
                for node in (left,right):
                    if isinstance(node,str) and nodes[node][0] is not None:
                        frontier_values.add(full[node])
                        pending.append(node)
        assert base["depth"]==levels[query]
        if "intermediate_values" in base:
            assert frontier_values==set(base["intermediate_values"])
        original=dict(zip(base["option_ids"],base["choices"],strict=True))
        gold_id=base["option_ids"][base["gold"]]
        assert int(original[gold_id])==full[query]
        c["programs"]+=1
        for (v,cut),r in cell.items():
            menu=dict(zip(r["option_ids"],r["choices"],strict=True))
            assert len(menu)==len(r["choices"])==len(set(r["choices"]))
            assert all(re.fullmatch(r"[0-9]",choice) for choice in r["choices"])
            assert gold_id==r["option_ids"][r["gold"]]
            assert all(menu[k]==original[k] for k in original.keys() & menu.keys())
            if v in ("original","oracle","wrong","irrelevant"):
                assert list(menu.items())==list(original.items())
                continue
            assert r["question"]==base["question"]
            if v=="reverse":
                assert r["option_ids"]==base["option_ids"][::-1]
            elif v=="shuffle":
                assert menu==original and r["option_ids"] not in (base["option_ids"],base["option_ids"][::-1])
            elif v in ("drop_one","drop_multiple"):
                assert menu.keys() < original.keys() and len(original)-len(menu)==(1 if v=="drop_one" else 2)
            elif v=="add_distractor":
                assert menu.keys() > original.keys() and len(menu)==len(original)+1
            else:
                raise ValueError(v)
            c["perturbed_menus"]+=1
        for cut in {cut for _,cut in cell if cut}:
            trio=[cell[v,cut] for v in ("oracle","wrong","irrelevant")]
            states=[]
            for r in trio:
                assert r["cut"]+r["remaining_steps"]==r["depth"]==base["depth"]
                body,hint=r["question"].split(ATTACHMENT)
                assert body==base["question"]
                pairs=[re.fullmatch(r"([A-Z]) = ([0-9])\.",line).groups() for line in hint.splitlines()]
                states.append({k:int(v) for k,v in pairs})
                assert len(states[-1])==len(pairs)
            live={var for dest,(op,a,b) in nodes.items() if op and levels[dest]>cut
                  for var in (a,b) if isinstance(var,str) and levels[var]<=cut}
            good,bad,unrelated=states
            assert good.keys()==bad.keys()==live and query not in live
            assert all(good[k]==full[k]!=bad[k] for k in live)
            assert len(good)==len(unrelated) and not unrelated.keys() & nodes.keys()
            assert execute(nodes,levels,cut,good)[query]==full[query]!=execute(nodes,levels,cut,bad)[query]
            assert len({len(r["question"]) for r in trio})==1
            if tok:
                assert len({len(tok.encode(r["question"],add_special_tokens=False).ids) for r in trio})==1
                c["token_matched_triads"]+=1
            c["oracle_triads"]+=1
    return dict(c)


def source_keys(data):
    """Check each selected label and ordered menu against the immutable raw file."""
    import pyarrow.parquet as pq
    lock=json.loads((ROOT/"configs/system_one_math_sources_20261203.json").read_bytes())
    cache={}
    for name,spec in lock["remote"].items():
        path=next(p for p in (ROOT/".cache"/d/name for d in ("system_one_math_sources","kev_mcq_sources")) if p.exists())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==spec["sha256"]
        if path.suffix==".zip":
            with zipfile.ZipFile(path) as f:
                raw=json.loads(f.read("test.json"))
        elif path.suffix==".parquet":
            raw=pq.read_table(path).to_pylist()
        else:
            raw=[json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]
        cache[name]=raw
    for name,key in (("mmlupro.parquet","question_id"),("tal.jsonl","queId"),("commonsenseqa.jsonl","id")):
        cache[name]={str(r[key]):r for r in cache[name]}
    who_labs={r["qid"]:r["gold"] for r in map(json.loads,(ROOT/"results/system_one_d123_20261202/labels/who_regression.jsonl").read_bytes().splitlines())}
    who_rows={r["qid"]:r for r in map(json.loads,(ROOT/"results/system_one_d123_20261202/who_regression.jsonl").read_bytes().splitlines())}
    counts=Counter()
    for r in data:
        if r["group"]=="controlled":
            continue
        b=r["benchmark"]
        qid=r["base_id"].removeprefix(b+"/")
        if b=="MathQA":
            source=cache["mathqa.zip"][int(qid)]
            menu=re.split(r"(?:^|,\s*)[abcde]\s*\)\s*",source["options"])[1:]
            gold=ord(source["correct"])-ord("a")
        elif b in ("SAT-Math","AQuA-RAT"):
            filename="sat.jsonl" if b=="SAT-Math" else "aqua_test_26b64ed.jsonl"
            source=cache[filename][int(qid)-(b=="AQuA-RAT")]
            menu=[re.sub(r"^\s*\(?\s*[A-Z]\s*[).]\s*","",s) for s in source["options"]]
            gold=ord(source.get("label") or source["correct"])-ord("A")
        elif b=="MMLU-Pro-Math":
            source=cache["mmlupro.parquet"][qid]
            menu,gold=source["options"],ord(source["answer"])-ord("A")
        elif b.startswith("MMLU-"):
            source=cache[b.removeprefix("MMLU-")+".parquet"][int(qid)]
            menu,gold=source["choices"],source["answer"]
        elif b=="TAL-SCQ5K-EN":
            source=cache["tal.jsonl"][qid]
            menu=[ss[0]["content"] for ss in source["answer_option_list"]]
            gold=[ss[0]["aoVal"] for ss in source["answer_option_list"]].index(source["answer_value"])
        elif b=="CommonsenseQA":
            source=cache["commonsenseqa.jsonl"][qid]
            menu=[o["text"] for o in source["question"]["choices"]]
            gold=[o["label"] for o in source["question"]["choices"]].index(source["answerKey"])
        elif b=="GSM8K-MC":
            source=cache["gsm8k.parquet"][int(qid)]
            menu=r["choices"]
            gold=menu.index(str(int(source["answer"].split("####")[-1].strip().replace(",",""))))
            assert r["question"]==source["question"].strip()
        elif b=="Who&When-Pro":
            menu=[o["text"] for o in who_rows[qid]["candidates"]]
            gold=[o["id"] for o in who_rows[qid]["candidates"]].index(who_labs[qid][0])
        else:
            raise ValueError(b)
        assert [s.strip() for s in menu]==r["choices"] and gold==r["gold"],r["item_id"]
        counts[b]+=1
    return dict(counts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data/processed/system_one_math_20261203")
    p.add_argument("--out",type=Path,default=ROOT/"results/system_one_math_20261203/panel_audit.json")
    p.add_argument("--tokenizer",type=Path)
    args=p.parse_args()
    tokenizer=args.tokenizer
    if tokenizer is None:
        tokenizer=next((ROOT/".cache/huggingface/hub/models--Qwen--Qwen3.5-4B-Base/snapshots").glob("*/tokenizer.json"),None)
    tok=None
    if tokenizer:
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(tokenizer))
    info={"tokenizer_sha256":hashlib.sha256(tokenizer.read_bytes()).hexdigest() if tok else None,"sets":{}}
    mf=json.loads((args.data/"manifest.json").read_bytes())
    sets={}
    for name in ("smoke","compact","core","extended"):
        data=(args.data/f"{name}.jsonl").read_bytes()
        rows=[json.loads(s) for s in data.splitlines()]
        assert hashlib.sha256(data).hexdigest()==mf["sets"][name]["sha256"]
        ids={r["item_id"]:r for r in rows}
        assert len(ids)==len(rows)
        sets[name]=ids
        info["sets"][name]=inspect_panel(rows,tok)
    for a,b in (("compact","core"),("core","extended")):
        assert all(sets[b].get(k)==r for k,r in sets[a].items())
    info["extended_source_keys_checked"]=source_keys(sets["extended"].values())
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(info)


if __name__=="__main__":
    main()
