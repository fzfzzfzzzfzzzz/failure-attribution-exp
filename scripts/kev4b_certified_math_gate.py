"""Certify answers for a restricted, deterministic subset of arithmetic statements."""
import argparse
import ast
from collections import Counter
from fractions import Fraction
from math import gcd, isqrt, lcm
from pathlib import Path
import re
import json
from functools import reduce

from kev4b_signal_design import read, frozen, dump, rowkey
from kev4b_three_design import sha

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"results/kev4b_aqua_depth_20261202"
OUT = ROOT/"results/kev4b_safe_switch_20261202/certified"
INT = r"[1-9]\d{0,7}"
def tidy(s):
    return " ".join(s.replace("−","-").replace("–","-").split()).strip()


def option_number(option):
    s = re.sub(r"^"+re.escape(option["id"])+r"\)\s*", "", tidy(option["text"]), flags=re.I)
    atom = r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?"
    if not re.fullmatch(fr"[+-]?{atom}(?:/\d+)?",s):
        return None
    a,sep,b = s.replace(",","").partition("/")
    if sep and not int(b):
        return None
    return Fraction(a)/(int(b) if sep else 1)


def affine(expr, variable):
    """Return (coefficient, constant) using only literal arithmetic on one variable."""
    if not re.fullmatch(r"[0-9a-z.+*/() -]{1,65}",expr) or "**" in expr or "//" in expr:
        raise ValueError()
    expr = re.sub(fr"(?<=[0-9)])(?={variable}|\()", "*",expr).strip()
    def walk(node):
        if isinstance(node,ast.Constant):
            literal=ast.get_source_segment(expr,node)
            if re.fullmatch(r"\d+(?:\.\d+)?",literal):
                return 0,Fraction(literal)
        if isinstance(node,ast.Name) and node.id==variable:
            return 1,Fraction(0)
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
            m,b=walk(node.operand)
            return (-m,-b) if isinstance(node.op,ast.USub) else (m,b)
        if isinstance(node,ast.BinOp):
            m,b=walk(node.left); k,c=walk(node.right)
            if isinstance(node.op,ast.Add): return m+k,b+c
            if isinstance(node.op,ast.Sub): return m-k,b-c
            if isinstance(node.op,ast.Mult) and not (m and k): return m*c+k*b,b*c
            if isinstance(node.op,ast.Div) and not k and c: return Fraction(m)/c,b/c
        raise ValueError()
    return walk(ast.parse(expr,mode="eval").body)


def certificate(stem):
    s = tidy(stem).lower().rstrip("?.:").strip()
    def match(p):
        return re.fullmatch(p,s)
    m = match(r"if ([^=,]+)\s*=\s*([^=,]+)\s*,\s*(?:then ([a-z])\s*=|what is (?:the value of )?([a-z]))")
    if m:
        variable=m[3] or m[4]
        try:
            a,b=affine(m[1],variable); c,d=affine(m[2],variable)
        except (SyntaxError,ValueError,ZeroDivisionError):
            return
        if a!=c: return "affine_equation", Fraction(d-b)/(a-c)
    m = match(fr"(?:find|what is) the (?:smallest|least) number (?:that must be |to be |which should be )(added to|subtracted from) ({INT}) to make it a perfect square")
    if m:
        n=int(m[2]); r=isqrt(n)
        if r*r!=n:
            return "nearest_square", (r+1)**2-n if m[1]=="added to" else n-r*r
    m = match(fr"(?:find|what is) the (?:total )?number of (?:positive )?(?:factors|divisors) of ({INT})\s*\(including 1 and ({INT})\)")
    if m and m[1]==m[2]:
        n=int(m[1]); return "divisors", sum(2 if i*i!=n else 1 for i in range(1,isqrt(n)+1) if n%i==0)
    m = match(fr"(?:the|find the|what is the) (l\.?c\.?m\.?|h\.?c\.?f\.?|gcd|least common multiple|greatest common divisor) of ((?:{INT}\s*,\s*)*{INT}\s*(?:,?\s*and\s+){INT})(?: is)?")
    if m:
        nums=list(map(int,re.findall(r"\d+",m[2])))
        return "lcm_gcd",reduce(lcm if m[1].startswith("l") else gcd,nums)
    m=match(fr"what is the lowest positive integer that is divisible by each of the integers ({INT}) through ({INT}), inclusive")
    if m:
        a,b=map(int,m.groups())
        if a<=b<=500: return "lcm_gcd",lcm(*range(a,b+1))
    m=match(fr"(?:find|what is) the (smallest|largest) (?:number of (\d+) digits|(\d+)[- ]digit number) which is\s*exactly divisible by ({INT})")
    if m:
        digits=int(m[2] or m[3]); divisor=int(m[4])
        if 1<=digits<=15:
            lo,hi=10**(digits-1),10**digits-1
            n=((lo+divisor-1)//divisor if m[1]=="smallest" else hi//divisor)*divisor
            if lo<=n<=hi: return "decimal_multiples",n
    m=match(fr"how many (\d+)[- ]digit numbers are divisible by ({INT})(?: in all)?")
    if m:
        digits,n=map(int,m.groups())
        if 1<=digits<=15: return "decimal_multiples",(10**digits-1)//n-(10**(digits-1)-1)//n
    m=match(fr"what is the (?:smallest no\. that should be added to|least number should be added to) ({INT})(?:, so the sum of the number is completely| to make it exactly) divisible by ({INT})")
    if m:
        n,d=map(int,m.groups())
        if n%d: return "decimal_multiples",(-n)%d
    m=match(fr"what is the sum of the multiples of ({INT}) between ({INT}) and ({INT}) inclusive")
    if m:
        step,lo,hi=map(int,m.groups())
        if lo<=hi:
            a=(lo+step-1)//step; b=hi//step
            return "bounded_sum",step*(a+b)*max(0,b-a+1)//2
    m=match(fr"what is the sum of the (odd|even) integers from ({INT}) to ({INT}),? inclusive")
    if m:
        lo,hi=int(m[2]),int(m[3])
        if lo<=hi:
            p=int(m[1]=="odd");a=lo+(lo%2!=p);b=hi-(hi%2!=p)
            return "bounded_sum",(a+b)*max(0,(b-a)//2+1)//2
    m=match(fr"find the unit's digit in ({INT})\^({INT})\s*([+*])\s*({INT})\^({INT})")
    if m:
        a,b=pow(int(m[1]),int(m[2]),10),pow(int(m[4]),int(m[5]),10)
        return "last_digit",(a+b if m[3]=="+" else a*b)%10


def winner(view):
    return view["order"][max(range(len(view["order"])),key=lambda i:view["logits"][i])]


def predict():
    OUT.mkdir(parents=True,exist_ok=True)
    questions=read(DATA/"test_inputs.jsonl")
    certified={}
    for q in questions:
        result=certificate(q["evidence"])
        if result is None: continue
        family,value=result
        opts={c["id"]:option_number(c) for c in q["candidates"]}
        if None in opts.values() or len(set(opts.values()))!=5 or value not in opts.values(): continue
        certified[rowkey(q)]=(family,str(value),next(k for k,v in opts.items() if v==value))
    rows=[]
    for r in read(DATA/"test_bundles.jsonl"):
        top=winner(r["original"])
        family,value,target=certified.get(rowkey(r),(None,None,None))
        supporting=[]
        for v in r["single"]:
            if target and top in v["order"] and target in v["order"] and winner(v)==target:
                removed,=set("ABCDE")-set(v["order"]);supporting.append(removed)
        rows.append({"dataset":r["dataset"],"qid":r["qid"],"raw":top,"certificate":family,"value":value,"target":target,
                     "certificate_policy":target or top,"single_supported_policy":target if supporting else top,
                     "supporting_removed":supporting, "split":r["split"]})
    assert len(rows)==1600
    frozen(OUT/"blind.jsonl",dump(rows))
    meta={"n":len(rows),"certified":len(certified),"blind":sha(OUT/"blind.jsonl"),"script":sha(Path(__file__)),"input":sha(DATA/"test_inputs.jsonl"),"bundles":sha(DATA/"test_bundles.jsonl")}
    frozen(OUT/"seal.json",(json.dumps(meta,indent=2)+"\n").encode()); print(meta)


def score():
    mark=json.loads((OUT/"seal.json").read_bytes());assert mark["blind"]==sha(OUT/"blind.jsonl") and mark["script"]==sha(Path(__file__))
    ys={rowkey(r):r["gold"][0] for r in read(DATA/"test_labels.jsonl")}
    rows=read(OUT/"blind.jsonl");assert set(map(rowkey,rows))==set(ys)
    out={"n":len(rows),"certified":sum(r["certificate"] is not None for r in rows),
         "official_agrees_with_certificate":sum(r["target"]==ys[rowkey(r)] for r in rows if r["certificate"]),
         "families":dict(Counter(r["certificate"] for r in rows if r["certificate"]))}
    for p in ("certificate_policy","single_supported_policy"):
        ch=[r for r in rows if r[p]!=r["raw"]]
        out[p]={"switches":len(ch),"rescued":sum(r[p]==ys[rowkey(r)] for r in ch),"harmed":sum(r["raw"]==ys[rowkey(r)] for r in ch),
                "examples":[{**r,"gold":ys[rowkey(r)]} for r in ch]}
    frozen(OUT/"summary.json",(json.dumps(out,indent=2)+"\n").encode());print(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["predict","score"])
    (predict if p.parse_args().action=="predict" else score)()
