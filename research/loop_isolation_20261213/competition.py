"""Return decision vectors with the same causal prefix under real candidate removals."""
import json,hashlib,argparse,subprocess,io,zipfile,time
from pathlib import Path
from extract import load_model,encode_view,prepare,read_decision,digest,read_jsonl,ExitStack,fcntl

def run(a):
    protocol=json.loads(Path("protocol.json").read_bytes())
    assert digest(Path("inputs.jsonl"))==protocol["inputs"] and digest(Path("extract.py"))==protocol["extract"]
    requests=read_jsonl(Path("remove.jsonl"))
    assert len(requests)==134+132+279
    take={r["qid"]:r["menus"] for r in requests}
    xs=[r for r in read_jsonl(Path("inputs.jsonl")) if r["split"] in ("ww","test","framework_holdout")]
    assert set(take)=={r["qid"] for r in xs}
    xs=xs[a.index::3]
    out=Path(f"menu{a.index}.zip")
    assert not out.exists()
    tok,model,tree,meta=load_model(a)
    assert all(meta[k]==v for k,v in protocol["checkpoint"].items())
    import numpy as np,torch
    report=dict(script=digest(Path(__file__)),index=a.index,protocol=digest(Path("protocol.json")),
                menus=digest(Path("remove.jsonl")),meta=meta,rows=[])
    start=time.perf_counter()
    with torch.inference_mode(),zipfile.ZipFile(out.with_suffix(".tmp"),"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for j,r in enumerate(xs):
            q=r["qid"]
            order=list(r["menu"])
            menus={"full":order,**take[q]}
            _,iso=encode_view(r,order,tok,model)
            p=iso["opt"].index(0)
            spans=[]
            s=p
            for end in iso["opt_idx"][0]:
                spans.append(range(s,end+1))
                s=end+1
            t=time.perf_counter()
            cache=model.lm(input_ids=torch.tensor([iso["ids"][:p]],device=tree.device),use_cache=True).past_key_values
            prep=prepare(tree,iso,order,cache,p,spans)
            torch.cuda.synchronize()
            t1=time.perf_counter()
            readings=[]
            for keep in menus.values():
                slots=[order.index(x) for x in keep]
                assert slots==sorted(set(slots)) and len(keep)>=1
                readings.append(read_decision(tree,prep,slots))
            arr=torch.stack(readings).half().cpu().numpy()
            t2=time.perf_counter()
            assert np.isfinite(arr).all()
            buf=io.BytesIO()
            np.save(buf,arr,allow_pickle=False)
            raw=buf.getvalue()
            z.writestr(q+".npy",raw)
            report["rows"].append(dict(qid=q,views=list(menus),elapsed=[t1-t,t2-t1],sha256=hashlib.sha256(raw).hexdigest()))
            del cache,prep
            if j%20==0 or j+1==len(xs):
                print(j+1,len(xs),q,round(time.perf_counter()-start,2),flush=True)
    out.with_suffix(".tmp").replace(out)
    report.update(sha256=digest(out),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    out.with_suffix(".json").write_text(json.dumps(report,indent=2))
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
        for path in (Path(f"menu{a.index}.lock"),a.root/f".cache/p2_gpu{a.gpu}.lock"):
            f=stack.enter_context(path.open("a"))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(["nvidia-smi","-i",str(a.gpu),"--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
        run(a)
