"""Additional preregistered cross-check on the same 27B Clef release as the 24 program tasks."""
import argparse
import json
import gc
import platform
import time
from pathlib import Path
import torch
import transformers
from abcd_c import sha, write, rows
from system_one_math_models import RELEASES
import system_one_math_27b as runner


def main(a):
    torch.set_num_threads(4)
    torch.manual_seed(20261213)
    assert torch.cuda.device_count()==1
    inp=Path('inputs.jsonl')
    assert sha(inp)==json.loads(Path('protocol.json').read_bytes())['inputs_sha256']
    items=sorted(rows(inp),key=lambda x:(-len(x["state"]),x["qid"]))
    instruction,=set(r["instruction"] for r in items)
    runner.INSTRUCTION=instruction
    target=a.out
    target.mkdir(exist_ok=True)
    cfg=dict(model="clef",revision=RELEASES["clef"][1],inputs_sha256=sha(inp),
             runner_sha256=sha(Path(__file__)),helper_sha256=sha(Path(runner.__file__)),
             device="cuda:0",gpu=torch.cuda.get_device_name(0),host=platform.node(),
             torch=torch.__version__,transformers=transformers.__version__,precision="BF16",
             resident=a.resident, instruction=instruction, order="Original, reverse and single in a single batch per record. On CUDA OOM retry individually. Full text only.")
    print(cfg,flush=True)
    setup=target/"setup.json"
    if setup.exists():assert json.loads(setup.read_bytes())==cfg
    else:write(setup,cfg)
    adapter,calculate,placement=runner.load(a)
    write(target/"layers.json",placement)
    fpath=target/"predictions.jsonl"
    previous=rows(fpath) if fpath.exists() else []
    assert len(previous)%3==0
    skip={r["qid"] for r in previous}
    with fpath.open("a",encoding="utf-8") as f,torch.inference_mode():
        for ix,r in enumerate(items):
            if r['qid'] in skip: continue
            order=r["views"]
            panel=[dict(question=r['state'],choices=[r["options"][i] for i in ids]) for ids in order.values()]
            t=time.monotonic()
            vals=None
            try: vals=calculate(panel)
            except torch.cuda.OutOfMemoryError:print("retry as singleton",r["qid"],flush=True)
            batched=vals is not None
            if vals is None:
                gc.collect()
                torch.cuda.empty_cache()
                vals=[calculate([example])[0] for example in panel]
            torch.cuda.synchronize()
            total=time.monotonic()-t
            if ix==0:
                direct=adapter.predict(panel[0]["question"],instruction,panel[0]["choices"])
                z,n=vals[0]
                assert direct["input_tokens"]==n
                check=dict(qid=r["qid"],single=direct["probabilities"],batch=z,match=direct["choice_index"]==z.index(max(z)))
                print("Check",check["match"],flush=True)
                write(target/"validation.json",check)
            for (arm,ids),(probs,n) in zip(order.items(),vals,strict=True):
                assert len(probs)==len(ids) and abs(sum(probs)-1)<0.0001
                best=probs.index(max(probs))
                y=dict(model="clef",qid=r["qid"],arm=arm,order=ids,choice=ids[best],choice_index=best,
                       input_tokens=n,probabilities=probs,output_tokens=0,batch_size=3 if batched else 1,
                       seconds_for_all_views=total)
                f.write(json.dumps(y,allow_nan=False)+"\n")
            f.flush()
            print(ix+1,r["qid"],vals[0][1],round(total,2),torch.cuda.max_memory_allocated()//2**20,flush=True)
    assert len(rows(fpath))==402
    write(target/"complete.json",dict(rows=402,setup_sha256=sha(setup),predictions_sha256=sha(fpath)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("clef"))
    p.add_argument("--resident",type=int,default=12)
    p.set_defaults(model="clef",auxiliary=0)
    main(p.parse_args())
