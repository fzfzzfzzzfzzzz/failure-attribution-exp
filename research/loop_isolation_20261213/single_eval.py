"""Compare single-option batch execution to F feature batching and deletion replay."""
import csv,io,json,hashlib,zipfile
import torch
import numpy as np
from features import DATA,OUT,HERE,sha,dump,lines,inputs,Bank
from mechanism import weights
from learned_eval import D

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    bank=Bank(inputs(),"ww","cpu")
    pos={r["qid"]:i for i,r in enumerate(bank.rows)}
    labels={r["qid"]:r["gold"] for r in lines(D/"labels.jsonl")}
    archive={r["qid"]:r for r in lines(OUT/"predictions.jsonl")}
    protocol=json.loads((DATA/"protocol.json").read_bytes())
    models={name:weights(name) for name in ("ind3","trace3")}
    rows=[]
    for j in range(3):
        z=DATA/f"single{j}.zip"
        meta=json.loads(z.with_suffix(".json").read_bytes())
        assert sha(z)==meta["sha256"] and sha(HERE/"single_path.py")==meta["script"]
        assert meta["protocol"]==sha(DATA/"protocol.json") and meta["index"]==j
        assert all(meta["meta"][key]==value for key,value in protocol["checkpoint"].items())
        with zipfile.ZipFile(z) as files:
            for r in meta["rows"]:
                q=r["qid"]
                i=pos[q]
                k=len(r["order"])
                assert bank.rows[i]["order"]==r["order"] and r["keep"]==r["order"][1:][::-1]
                raw=files.read(q+".npy")
                assert hashlib.sha256(raw).hexdigest()==r["raw_sha256"]
                a=torch.from_numpy(np.load(io.BytesIO(raw),allow_pickle=False)).float()
                assert a.shape==(3*k+1,2560) and a.isfinite().all()
                args,_=bank.batch([i])
                s,opts,context=a[:k][None],a[k:2*k][None],a[2*k][None]
                assert torch.equal(s,args[0])
                mask=args[-2]
                full=args[-1]
                keep=full[:,1:].flip(1)
                reduced=torch.full_like(opts,torch.nan)
                reduced[0,keep[0]]=a[2*k+1:-1]
                context2=a[-1][None]
                assert abs(float((context-context2).abs().max())-r["context_error"])<1e-5
                assert abs(float((opts[:,1:]-reduced[:,1:]).abs().max())-r["branch_error"])<1e-5
                for name,model in models.items():
                    z0=np.array(archive[q]["scores"][name][0])
                    orig=model(s,opts,None,context,mask,full)[0].numpy()
                    new=model(s,reduced,None,context2,mask,keep)[0].numpy()
                    orig_keep=orig[1:][::-1]
                    def top(v,order):
                        return min(a for x,a in zip(v,order) if x==max(v))
                    expected=top(orig_keep,r["keep"])
                    actual=top(new,r["keep"])
                    before=top(z0,r["order"])
                    single=top(orig,r["order"])
                    d=new-orig_keep
                    rows.append(dict(qid=q,model=name,k=k,old=before,single=single,
                        old_hit=int(before==labels[q]),single_hit=int(single==labels[q]),
                        batch_changed=int(single!=before),batch_max_abs=float(abs(orig-z0).max()),
                        deleted_expected=expected,deleted_actual=actual,deleted_switch=int(expected!=actual),
                        deleted_max_abs=float(abs(d).max()),deleted_max_gap=float(np.ptp(d)),
                        branch_error=r["branch_error"],context_error=r["context_error"],
                        prefix_s=r["elapsed"][0],full_s=r["elapsed"][1],deleted_s=r["elapsed"][2]))
    results={}
    for name in models:
        panel=[r for r in rows if r["model"]==name]
        assert len(panel)==len(pos)==len(set(r["qid"] for r in panel))==134
        totals={key:sum(r[key] for r in panel) for key in ("old_hit","single_hit","batch_changed","deleted_switch")}
        maxima={key:max(r[key] for r in panel) for key in ("batch_max_abs","deleted_max_abs","deleted_max_gap","branch_error","context_error")}
        times={key:np.mean([r[key] for r in panel]) for key in ("prefix_s","full_s","deleted_s")}
        results[name]=dict(n=len(panel),**totals,**maxima,**times)
    with (OUT/"single_cases.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(results)
    dump(OUT/"single_audit.json",dict(results=results,seed=41,script=sha(HERE/"single_eval.py"),
          predictions=sha(OUT/"predictions.jsonl"),cases=sha(OUT/"single_cases.csv"),
          shards={p.name:sha(p) for p in DATA.glob("single?.json")}))
if __name__=="__main__": main()
