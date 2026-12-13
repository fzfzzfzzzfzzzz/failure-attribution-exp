"""Clef-Flash native CPU inference sharing only an exact common causal prefix among three menus."""
import argparse
import copy
import json
import os
from pathlib import Path
import time
import platform
import torch
import transformers
from abcd_c import rows,sha,write
from jev_family_clef import encode_public, load_release_code
from system_one_math_models import RELEASES, choice_schema

def encode(r,order,api,processor):
    options=[r["options"][i] for i in order]
    rec=dict(qid=r["qid"],question_id="answer",evidence=r["state"],instruction=r["instruction"],
             candidates=[dict(id=k,description=v) for k,v in choice_schema(r["instruction"],options)["criteria"].items()])
    return encode_public(rec,api,processor,16384)[2]

def profile():
    return int(next(s.split()[1] for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")))//1024


def fp32_accumulation(model):
    """BF16 values via FP32 SGEMM on CPUs without AVX-512 BF16."""
    for layer in model.language_model.model.language_model.modules():
        if type(layer) is torch.nn.Linear and layer.weight.dtype==torch.bfloat16 and layer.weight.numel()>=512*512:
            w=layer.weight.detach().float()
            b=layer.bias.detach().float() if layer.bias is not None else None
            def project(x,w=w,b=b):
                return torch.nn.functional.linear(x.float(),w,b).to(x.dtype)
            layer.forward=project

def compute(r,api,processor,model,validate=False):
    tick=time.monotonic
    t=tick()
    orders=r["views"]
    enc={k:encode(r,v,api,processor) for k,v in orders.items()}
    seqs=[e.input_ids for e in enc.values()]
    p=len(os.path.commonprefix(seqs))//64*64
    assert p>0 and all(p<len(ids) for ids in seqs)
    body=model.language_model.model.language_model
    emb=model.language_model.get_output_embeddings().weight
    outputs=body(input_ids=torch.tensor([seqs[0][:p]]),use_cache=True,return_dict=True)
    t1=tick()
    result=[]
    for arm,e in enc.items():
        u=tick()
        batch=api.collate_records([e],processor.tokenizer.pad_token_id,torch.device("cpu"))
        assert tuple(batch["input_ids"][0].tolist())==tuple(e.input_ids)
        tail=body(input_ids=batch["input_ids"][:,p:],past_key_values=copy.deepcopy(outputs.past_key_values),
                  use_cache=True,return_dict=True)
        h=torch.cat((outputs.last_hidden_state,tail.last_hidden_state),dim=1)
        logits=model.head(h,batch["input_ids"],batch["attention_mask"],batch["records"],emb)[0][0].float()
        probs=logits.softmax(-1).tolist()
        choice=orders[arm][probs.index(max(probs))]
        result.append(dict(qid=r["qid"],arm=arm,model="clef-flash",order=orders[arm],choice=choice,
                      probabilities=probs,choice_index=probs.index(max(probs)),input_tokens=len(e.input_ids),
                      prefix_tokens=p,prefix_sec=t1-t,elapsed_sec=tick()-u,output_tokens=0))
        if validate and arm=="original":
            direct=model(batch)[0][0].float()
            check=dict(direct=direct.tolist(),cached=logits.tolist(),max_logit_difference=(direct-logits).abs().max().item(),
                       same_choice=direct.argmax().item()==logits.argmax().item())
            print("Uncached validation",check,flush=True)
            assert check["same_choice"] and check["max_logit_difference"]<.25
            write(validate,check)
    return result

def main(a):
    torch.manual_seed(20261213)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","8")))
    d=a.out
    d.mkdir(exist_ok=True)
    fp=d/"predictions.jsonl"
    processed=rows(fp) if fp.exists() else []
    assert len(processed)%3==0
    ids={r["qid"] for r in processed}
    inp=Path("inputs.jsonl")
    assert sha(inp)==json.loads(Path("protocol.json").read_bytes())["inputs_sha256"]
    setup=dict(model='clef-flash',revision=RELEASES['clef-flash'][1],device='cpu',precision='bfloat16',fp32_accum=a.fp32_accum,
               torch=torch.__version__,transformers=transformers.__version__,host=platform.node(),
               inputs_sha256=sha(inp), release_sha256=sha(a.weights/'joint_schema_model.py'),
               runner_sha256=sha(Path(__file__)),helper_sha256=sha(Path("jev_family_clef.py")),
               threads=torch.get_num_threads())
    if (d/"setup.json").exists():
        assert setup==json.loads((d/"setup.json").read_bytes())
    else:
        write(d/"setup.json",setup)
    print(setup,profile(),flush=True)
    while profile()<43000: time.sleep(30)
    api=load_release_code(a.weights)
    model,proc=api.load_release_model(a.weights,device='cpu',dtype=torch.bfloat16)
    if a.fp32_accum:
        fp32_accumulation(model)
        print('FP32 accumulation ready',profile(),flush=True)
    items=sorted(rows(inp),key=lambda r:(len(r["state"]),r["qid"]))
    with torch.inference_mode(), fp.open("a",encoding="utf-8") as f:
        for idx,r in enumerate(items):
            if r['qid'] in ids:continue
            while profile()<14000: time.sleep(30)
            t=time.monotonic()
            recs=compute(r,api,proc,model,d/"validation.json" if idx==0 else False)
            f.write("".join(json.dumps(row,allow_nan=False)+"\n" for row in recs))
            f.flush()
            print(idx+1,r["qid"],recs[0]['input_tokens'],round(time.monotonic()-t,2),profile(),flush=True)
    assert len(rows(fp))==402
    write(d/"complete.json",dict(rows=402,setup_sha256=sha(d/"setup.json"),predictions_sha256=sha(fp)))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--fp32-accum',action='store_true')
    p.add_argument('--out',type=Path,default=Path("clef-flash"))
    main(p.parse_args())
