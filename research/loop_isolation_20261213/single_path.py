"""Rebuild each retained option as a batch of one on raw KEV, before any local G labels are read."""
from extract import step_pool,load_model,encode_view,digest,read_jsonl,ExitStack,fcntl
import argparse,hashlib,io,json,subprocess,time,zipfile
from pathlib import Path

def branches(iso,p,model,cache):
    import torch
    def tail(ids):
        return model._rows_hidden([(ids,list(range(p,p+len(ids))))],cache=cache,prefix_len=p)[0][-1].clone()
    context=tail([iso["ids"][-1]])
    opts=[]
    start=p
    for j in iso["opt_idx"][0]:
        opts.append(tail(iso["ids"][start:j+1]))
        start=j+1
    return torch.stack(opts),context

def execute(a):
    spec=json.loads(Path("protocol.json").read_bytes())
    assert digest(Path("inputs.jsonl"))==spec["inputs"] and digest(Path("extract.py"))==spec["extract"]
    allrows=[r for r in read_jsonl(Path("inputs.jsonl")) if r["split"]=="ww"]
    assert len(allrows)==134
    rows=allrows[a.index::3]
    tok,model,tree,meta=load_model(a)
    assert all(meta[k]==v for k,v in spec["checkpoint"].items())
    import torch,numpy as np
    path=Path(f"single{a.index}.zip")
    ready=path.with_suffix(".json")
    assert not path.exists() and not ready.exists()
    report=dict(index=a.index,meta=meta,protocol=digest(Path("protocol.json")),script=digest(Path(__file__)),rows=[])
    with torch.inference_mode(),zipfile.ZipFile(path.with_suffix(".tmp"),"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for j,r in enumerate(rows):
            k=list(r["menu"])
            keep=k[1:][::-1]
            _,iso=encode_view(r,k,tok,model)
            _,short=encode_view(r,keep,tok,model)
            p=iso["opt"].index(0)
            assert p==short["opt"].index(0) and iso["ids"][:p]==short["ids"][:p]
            torch.cuda.synchronize()
            t=time.perf_counter()
            run=model.lm(input_ids=torch.tensor([iso["ids"][:p]],device=tree.device),use_cache=True)
            cache=run.past_key_values
            steps=step_pool(r,tok,iso,run.last_hidden_state[0])
            del run
            torch.cuda.synchronize()
            t1=time.perf_counter()
            opts,context=branches(iso,p,model,cache)
            torch.cuda.synchronize()
            t2=time.perf_counter()
            pruned,context2=branches(short,p,model,cache)
            torch.cuda.synchronize()
            t3=time.perf_counter()
            assert cache.get_seq_length()==p and torch.isfinite(pruned).all()
            e=(opts[1:].flip(0)-pruned).abs().max().item()
            f=(context-context2).abs().max().item()
            data=torch.cat([steps,opts,context[None],pruned,context2[None]]).cpu().half().numpy()
            assert np.isfinite(data).all()
            out=io.BytesIO()
            np.save(out,data,allow_pickle=False)
            raw=out.getvalue()
            z.writestr(r["qid"]+".npy",raw)
            report["rows"].append(dict(qid=r["qid"],order=k,keep=keep,prefix=p,
                elapsed=[t1-t,t2-t1,t3-t2],branch_error=e,context_error=f,raw_sha256=hashlib.sha256(raw).hexdigest()))
            if j%5==0: print(j+1,len(rows),r["qid"],round(t3-t,2),e,f,flush=True)
    path.with_suffix(".tmp").replace(path)
    report.update(sha256=digest(path),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    ready.write_text(json.dumps(report,indent=2))
    print("complete",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--index",type=int,required=True)
    p.set_defaults(cpu=False,threads=2)
    a=p.parse_args()
    assert 0<=a.index<3
    with ExitStack() as stack:
        for path in (Path(f"single{a.index}.lock"),a.root/f".cache/p2_gpu{a.gpu}.lock"):
            f=stack.enter_context(path.open("a"))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(["nvidia-smi","-i",str(a.gpu),"--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
        execute(a)
