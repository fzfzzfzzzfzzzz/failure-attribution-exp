"""Post-hoc, exact role coverage control. Dictionary built on frozen train titles alone."""
import re,unicodedata,hashlib,json
from route_eval import panels,evaluate,write,DIR,HERE,EX,sha,SPLITS

def roles(r):
    found=re.findall(r"(?m)^s\d{4} \| Agent (.+?) \| .+?$",r["state"])
    assert len(found)==len(re.findall(r"(?m)^s\d{4} \| .*?\n",r["state"]))>0,r["qid"]
    return {" ".join(unicodedata.normalize("NFKC",s).casefold().split()) for s in found}

def main():
    xs=[json.loads(line) for path in (HERE/"frozen/inputs.jsonl",EX/"inputs.jsonl") for line in path.read_bytes().splitlines()]
    vocab=set().union(*(roles(x) for x in xs if x["split"]=="train"))
    unseen={r["qid"]:bool(roles(r)-vocab) for r in xs if r["split"]!="train"}
    assert len(unseen)==697
    meta=dict(vocab=sorted(vocab),unknown=unseen,code=sha(HERE/"role_eval.py"),plan=sha(HERE/"复核约定.md"))
    (DIR/"role_gate.json").write_bytes((json.dumps(meta,indent=2,ensure_ascii=False)+"\n").encode())
    results=[]
    for y,p,_,d in panels():
        unknown=unseen[y["qid"]]
        for name,a,b in [("gate3","isolated","ind3"),("gate1","isolated","ind1"),("gate_shared","pointer","shared3")]:
            p[name]=p[a] if unknown else p[b]
        results.append((y,p,unknown,d))
    sums,diffs=[],[]
    for s in (*SPLITS,"extra"):
        for arm in (("full","pooled") if s=="ww" else ("full",)):
            rows=[r for r in results if r[0]["split"]==s and (r[0]["arm"]=="full")==(arm=="full")]
            for t in (("gold",) if s in ("ww","extra") else ("gold","strict_gold")):
                a,b=evaluate(s,arm,"roles",rows,t)
                sums.extend(r for r in a if r["method"].startswith("gate"))
                diffs.extend(r for r in b if r["method"].startswith("gate"))
                if t=="gold":
                    print(s,arm,"pointer",a[0]["to_pointer"],a[0]["n"],{r["method"]:round(float(r["correct"]),2) for r in a if r["method"].startswith("gate")})
    write("role_summary.csv",sums)
    write("role_contrasts.csv",diffs)
if __name__=="__main__": main()
