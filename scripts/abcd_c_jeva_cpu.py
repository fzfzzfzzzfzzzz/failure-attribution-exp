"""Preserve the release's choice path, caching just one exact state encoding per trajectory."""
from pathlib import Path
from argparse import ArgumentParser
import platform
import time
import json
import os
import torch
import transformers
from jeva import Jeva
from abcd_c import sha,rows,write
from system_one_math_models import checked_probabilities,RELEASES


def run(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","6")))
    torch.manual_seed(20261213)
    dest=args.out
    dest.mkdir(exist_ok=True)
    inp=Path("inputs.jsonl")
    assert sha(inp)==json.loads(Path("protocol.json").read_bytes())["inputs_sha256"]
    paths=Path("jeva_files.json")
    manifest=json.loads(paths.read_bytes())
    assert manifest["sha"]==RELEASES["jeva-4b"][1]
    for x in manifest["siblings"]:
        if x["rfilename"] not in [".gitattributes","README.md"]:
            assert (args.weights/x["rfilename"]).stat().st_size==x["size"]
    cfg=dict(model="jeva-4b",revision=manifest["sha"],device="cpu",host=platform.node(),
             adapter="Official Jeva.predict, no option cache, shared identical state only",
             torch=torch.__version__,transformers=transformers.__version__,threads=torch.get_num_threads(),
             inputs_sha256=sha(inp),runner_sha256=sha(Path(__file__)),weights_manifest_sha256=sha(paths),
             code_revision="e2104e0720100f979f2cdd456a1cbbee96da0abd",
             precision="BF16 backbone, FP32 accumulation for large BF16 linear maps (rounded back to BF16)")
    setup=dest/"setup.json"
    if setup.exists():assert cfg==json.loads(setup.read_bytes())
    else:write(setup,cfg)
    print(cfg,flush=True)
    api=Jeva.from_pretrained(str(args.weights.resolve()), device="cpu",cache="none",truncation="error",local_files_only=True)
    # Explicit FP32 accumulation for CPUs with no native BF16 instructions.
    for m in api.model.backbone.modules():
        if type(m) is torch.nn.Linear and m.weight.dtype==torch.bfloat16 and m.weight.numel()>=512*512:
            w=m.weight.detach().float()
            b=m.bias.detach().float() if m.bias is not None else None
            def linear(x, w=w, b=b):
                return torch.nn.functional.linear(x.float(),w,b).to(x.dtype)
            m.forward=linear
    fpath=dest/"predictions.jsonl"
    prev=rows(fpath) if fpath.exists() else []
    assert len(prev)%3==0
    skip={r["qid"] for r in prev}
    original=api.model.encode_state_inputs
    cache=[]
    def checked_state(x):
        if not cache:
            cache.append(({k:v.clone() for k,v in x.items()},original(x)))
        u,y=cache[0]
        assert x.keys()==u.keys() and all(torch.equal(x[k],u[k]) for k in x)
        return y
    api.model.encode_state_inputs=checked_state
    items=sorted(rows(inp),key=lambda r:(len(r["state"]),r["qid"]))
    with fpath.open("a",encoding="utf-8") as f,torch.inference_mode():
        for idx,r in enumerate(items):
            if r["qid"] in skip:continue
            t=time.monotonic()
            cache.clear()
            data=[]
            for arm,order in r["views"].items():
                before=time.monotonic()
                a=api.predict(r["state"],r["instruction"],"choice",[r["options"][i] for i in order],allow_null=False)
                assert a.usage.cached_option_tokens==0 and a.usage.truncated_tokens==0
                vals=checked_probabilities([a.probabilities[str(i)] for i in range(len(order))],len(order))
                assert vals[int(a.choice)]==max(vals)
                data.append(dict(qid=r["qid"],arm=arm,model="jeva-4b",order=order,choice=order[int(a.choice)],
                                 probabilities=vals,input_tokens=a.usage.input_tokens,output_tokens=0,
                                 choice_index=int(a.choice),elapsed_sec=time.monotonic()-before))
            f.write("".join(json.dumps(d,allow_nan=False)+"\n" for d in data))
            f.flush()
            print(idx+1,r["qid"],data[0]['input_tokens'],round(time.monotonic()-t,2),flush=True)
    assert len(rows(fpath))==402
    write(dest/"complete.json",dict(rows=402,setup_sha256=sha(setup),predictions_sha256=sha(fpath)))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--weights",type=Path,default=Path("jeva"))
    p.add_argument("--out",type=Path,default=Path("jeva-4b"))
    run(p.parse_args())
