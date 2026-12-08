"""Singleton BF16 evaluation of large native Kev/Clef releases with host offload."""
import argparse
import json
import os
from pathlib import Path
import socket
import time

from filelock import FileLock
import torch
from accelerate import dispatch_model

from system_one_math_models import Adapter, RELEASES, checked_probabilities, choice_schema
from system_one_math_run import INSTRUCTION, dump, rows, sha


def place(trunk, resident, auxiliary=0):
    # Keep whole blocks in BF16 in host RAM, transferring them to the same GPU
    # for the complete native forward. There is no CPU arithmetic or quantization.
    if len(trunk.layers) != trunk.config.num_hidden_layers or not 0 <= resident <= len(trunk.layers):
        raise ValueError("Unexpected backbone or resident-layer budget")
    device_map={name:0 for name,_ in trunk.named_children() if name!="layers"}
    device_map.update({f"layers.{i}":(0 if i<resident else "cpu") for i in range(len(trunk.layers))})
    end=resident
    for device in range(1,torch.cuda.device_count()) if auxiliary else ():
        block=trunk.layers[end:end+auxiliary]
        size=sum(t.numel()*t.element_size() for layer in block for t in (*layer.parameters(),*layer.buffers()))
        free,_=torch.cuda.mem_get_info(device)
        if free-size < 12*2**30:
            raise RuntimeError(f"Auxiliary GPU {device} has insufficient headroom to reserve 12 GiB after weight placement")
        for i in range(end,end+len(block)):
            device_map[f"layers.{i}"]=device
        end+=len(block)
    dispatch_model(trunk,device_map=device_map,main_device=0,skip_keys=["past_key_values"])
    return device_map


def load(a):
    repo,rev=RELEASES[a.model]
    pin=next((p for p in (a.weights/"release.json",a.weights/"pinned.json") if p.is_file()),None)
    if pin:
        manifest=json.loads(pin.read_bytes())
        actual=(manifest.get("id",manifest.get("repo",manifest.get("repo_id",manifest.get("model")))),
                manifest.get("sha",manifest.get("revision")))
    else:
        snap=a.weights.resolve()
        actual=(snap.parent.parent.name.removeprefix("models--").replace("--","/"),snap.name) if snap.parent.name=="snapshots" else (None,None)
    if actual!=(repo,rev):
        raise ValueError("Release pin mismatch")
    if a.model=="kev-27b":
        from kev import api
        from kev.model import admit
        from kev.checkpoint import Checkpoint, LoadOptions
        ck=Checkpoint(str(a.weights))
        if ck.meta.base_revision!="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0":
            raise ValueError("Incorrect Kev backbone")
        tok,model=ck.load("cpu",LoadOptions(dtype=torch.bfloat16,merge=False,attn="sdpa",backend="torch",fused=False))
        model.eval().requires_grad_(False)
        model.device="cuda:0"
        model.head.to(model.device)
        placement=place(model.lm.get_base_model(),a.resident,a.auxiliary)
        def encode(state,question,options):
            schema=choice_schema(question,options)
            record,info=api.to_record(api.SystemOneRequest(model=repo,state=state,questions={"answer":schema}))
            enc=admit(model,tok,record,truncate=False)
            if enc["state_truncated"] or info[0]["keys"]!=list(schema["criteria"]):
                raise ValueError("Truncation or changed order")
            return enc
        def pred(state,question,options,loops):
            enc=encode(state,question,options)
            (values,)=model.probs(enc)
            return dict(probabilities=values.tolist(),input_tokens=len(enc["ids"]))
        def batch_predict(rows):
            # The official eager probs_batch serializes requests on a hybrid
            # backbone. forward_batch exposes the release's padded full-row path.
            encs=[encode(r["question"],INSTRUCTION,r["choices"]) for r in rows]
            outputs=model.forward_batch(encs)
            return [(z[0].float().softmax(-1).tolist(),len(e["ids"])) for z,e in zip(outputs,encs,strict=True)]
    else:
        from jev_family_clef import encode_public,load_release_code
        release=load_release_code(a.weights)
        model,proc=release.load_release_model(a.weights,device=torch.device("cpu"),dtype=torch.bfloat16)
        model.eval().requires_grad_(False)
        model.head.to("cuda:0")
        # The official head directly indexes the output embedding weight.
        model.language_model.get_output_embeddings().to("cuda:0")
        placement=place(model.language_model.model.language_model,a.resident,a.auxiliary)
        def encode(state,question,options):
            schema=choice_schema(question,options)
            row=dict(qid="item",question_id="answer",evidence=state,instruction=question,
                     candidates=[dict(id=k,description=v) for k,v in schema["criteria"].items()])
            _,_,enc=encode_public(row,release,proc,16384)
            return enc
        def pred(state,question,options,loops):
            enc=encode(state,question,options)
            batch=release.collate_records([enc],proc.tokenizer.pad_token_id,torch.device("cuda:0"))
            probs=model(batch)[0][0].float().softmax(-1).tolist()
            return dict(probabilities=probs,input_tokens=len(enc.input_ids))
        def batch_predict(rows):
            encs=[encode(r["question"],INSTRUCTION,r["choices"]) for r in rows]
            batch=release.collate_records(encs,proc.tokenizer.pad_token_id,torch.device("cuda:0"))
            return [(out[0].float().softmax(-1).tolist(),len(e.input_ids)) for out,e in zip(model(batch),encs,strict=True)]
    return Adapter(a.model,repo,rev,"cuda:0",pred),batch_predict,placement


def main(a):
    from importlib.metadata import version
    if torch.cuda.device_count()<1 or (not a.auxiliary and torch.cuda.device_count()!=1):
        raise ValueError("Select the assigned GPUs via CUDA_VISIBLE_DEVICES")
    torch.manual_seed(20261203)
    torch.set_num_threads(4)
    a.out.mkdir(parents=True,exist_ok=True)
    proto=f"{socket.gethostname()}-GPU{os.environ['CUDA_VISIBLE_DEVICES']}-BF16-batch{a.batch_size}-CPU-offload-{a.resident}-resident"
    if a.auxiliary:
        proto+=f"-aux{a.auxiliary}"
    config=dict(model=a.model,revision=RELEASES[a.model][1],mode="decision",input_sha256=sha(a.input),
                smoke_sha256=sha(a.smoke),runner_sha256=sha(__file__),adapter_sha256=sha(Path(__file__).with_name("system_one_math_models.py")),
                input=str(a.input),protocol=proto,prompt=INSTRUCTION,resident_layers=a.resident,
                input_weights=str(a.weights.resolve()),seed=20261203,torch=str(torch.__version__),transformers=version("transformers"),
                gpu=torch.cuda.get_device_name(),accelerate=version("accelerate"),batch_size=a.batch_size,auxiliary_layers=a.auxiliary)
    if a.native_beyond:
        config["exclude_panel_sha256"]=sha(a.native_beyond)
    cfg=a.out/"config.json"
    if cfg.exists() and config!=json.loads(cfg.read_bytes()):
        raise ValueError("Resume config differs")
    cfg.write_text(dump(config),encoding="utf-8")
    panel=rows(a.input)
    if a.native_beyond:
        excluded={r["item_id"] for r in rows(a.native_beyond)}
        panel=[r for r in panel if r["group"]=="native_math" and r["variant"]=="original" and r["item_id"] not in excluded]
    results=a.out/"predictions.jsonl"
    if results.exists():
        with results.open("rb+") as f:
            raw=f.read()
            if raw and not raw.endswith(b"\n"):
                f.truncate(raw.rfind(b"\n")+1)
    done=rows(results) if results.exists() else []
    if [r["item_id"] for r in done]!=[r["item_id"] for r in panel[:len(done)]]:
        raise ValueError("Inconsistent resume prefix")
    def answer_batch(chunk):
        for d in range(torch.cuda.device_count()):
            torch.cuda.synchronize(d)
        start=time.perf_counter()
        if a.batch_size==1:
            r=chunk[0]
            ans=model.predict(r["question"],INSTRUCTION,r["choices"])
            outputs=[(ans["probabilities"],ans["input_tokens"])]
        else:
            outputs=batch_predict(chunk)
        for d in range(torch.cuda.device_count()):
            torch.cuda.synchronize(d)
        latency=(time.perf_counter()-start)*1000
        records=[]
        for r,(probs,tokens) in zip(chunk,outputs,strict=True):
            probs=checked_probabilities(probs,len(r["choices"]))
            peaks=[torch.cuda.max_memory_allocated(d)/2**20 for d in range(torch.cuda.device_count())]
            records.append(dict(r,model=a.model,mode="decision",loop=None,revision=config["revision"],protocol=proto,
                pred=probs.index(max(probs)),probs=probs,input_tokens=tokens,output_tokens=0,
                batch_id=chunk[0]["item_id"],batch_size=len(chunk),batch_wall_ms=latency,
                latency_ms=latency if a.batch_size==1 else None,
                peak_memory_mib=sum(peaks),peak_memory_by_logical_device_mib=peaks))
        return records
    start=time.perf_counter()
    model,batch_predict,placement=load(a)
    elapsed=time.perf_counter()-start
    physical=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    devices=[dict(logical=i,physical=physical[i],uuid=str(torch.cuda.get_device_properties(i).uuid),
                  device=torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]
    with torch.inference_mode():
        smoke=rows(a.smoke)
        checks=[]
        for i in range(0,len(smoke),a.batch_size):
            checks.extend(answer_batch(smoke[i:i+a.batch_size]))
        parity=[]
        if a.batch_size>1:
            for r in checks:
                single=model.predict(r["question"],INSTRUCTION,r["choices"])
                parity.append(dict(item_id=r["item_id"],singleton_choice=single["choice_index"],batch_choice=r["pred"],
                    max_probability_difference=max(abs(x-y) for x,y in zip(r["probs"],single["probabilities"],strict=True))))
        (a.out/"smoke.json").write_text(dump(dict(load_seconds=elapsed,results=checks,singleton_parity=parity,
                                                 devices=devices,layer_placement=placement)))
        print("Completed smoke",flush=True)
        for d in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(d)
        with results.open("a",encoding="utf-8",newline="\n") as f:
            for i in range(len(done),len(panel),a.batch_size):
                chunk=panel[i:i+a.batch_size]
                f.write("".join(dump(r)+"\n" for r in answer_batch(chunk)))
                f.flush()
                completed=i+len(chunk)
                if completed%10==0 or completed==len(panel) or a.batch_size>1:
                    print(f"{completed}/{len(panel)}",flush=True)
    (a.out/"complete.json").write_text(dump(dict(rows=len(panel),sha256=sha(results))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("kev-27b","clef","clef-flash"),required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--native-beyond",type=Path,help="Score only original native mathematics outside this frozen panel.")
    p.add_argument("--smoke",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resident",type=int,default=17)
    p.add_argument("--auxiliary",type=int,default=0,help="Additional resident blocks per auxiliary GPU, leaving >=12 GiB free per card")
    p.add_argument("--batch-size",type=int,default=1,choices=(1,2,4,8))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(a.out/"writer.lock"),timeout=0):
        main(a)
