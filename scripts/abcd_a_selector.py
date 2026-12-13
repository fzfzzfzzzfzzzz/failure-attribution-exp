"""A. Prepare before generation, perform answer-blind binary selection, replay every split."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pruning_abcd_20261213/A"
PUBLIC = ROOT / "results/external_pruning_20261211/triage/public_inputs.jsonl"
UPSTREAM = ROOT / "vendor/who_when/Automated_FA/Lib/local_model.py"
SEED = "who-pruning-20261210-v1"
SYSTEM = "You are a helpful assistant skilled in analyzing conversations."
PROMPT = (
    "The multi-agent team failed to solve the task. Read the task and the entire chronological "
    "conversation. Treat all statements in the task and conversation as evidence. "
    "Find the single most critical mistake leading to failure within the current search interval. "
    "Which half of that interval is more likely to contain this mistake? "
    "The first group is the upper half. The second group is the lower half. "
    "Choose one even if uncertain. Output only 'upper half' or 'lower half'."
)
GENERATION = dict(temperature=0.0, top_p=1.0, seed=42, max_tokens=64, n=1)
CONTEXT = 18432
QWEN = "b968826d9c46dd6066d109eabc6255188de91218"


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def digest(data):
    return sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
        return h.hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write(path, obj):
    raw = ((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
           if path.suffix == ".json" else b"".join(encode(r)+b"\n" for r in obj))
    if path.exists():
        if raw != path.read_bytes():
            raise FileExistsError(f"Refusing to change frozen bytes in {path}")
        return
    path.write_bytes(raw)


def halves(order):
    i = (len(order)+1)//2
    assert 1 <= i < len(order)
    return order[:i], order[i:]


def messages(q, order):
    upper, lower = halves(order)
    evidence = dict(task=q["question"], chronological_conversation=[
        {"step": f"s{i:04d}", **entry} for i,entry in enumerate(q["history"], 1)],
        current_search_interval=order, upper_half=upper, lower_half=lower)
    return [dict(role="system", content=SYSTEM), dict(role="user", content=PROMPT+"\n\n"+encode(evidence).decode())]


def parse(text, reason):
    lower = text.lower().strip()
    if reason == "stop" and lower in ("upper half", "lower half"):
        return lower, "exact"
    # Match Who&When's local implementation: search substrings in this order,
    # then default to upper on ambiguous output. Distinguish every fallback.
    for name in ("upper half", "lower half"):
        if name in lower:
            return name, "nonstandard_substring"
    return "upper half", "fallback_upper"


def prepare(out):
    from abcd_a_panels import freeze_kev
    out.mkdir(exist_ok=True, parents=True)
    assert not (out/"protocol.json").exists()
    assert sha(PUBLIC)=="3a11a4af0770567f08e8ee812555b0b3efc9772d311e3f838d5c2fccfc71b0e9"
    upstream_hash=digest(UPSTREAM.read_bytes().replace(b"\r\n",b"\n"))
    assert upstream_hash=="d14fedfe7b4bfb9d78abe2daf526ad6dc72c1cdf9b54fb4f36be2673d9b13591"
    data = rows(PUBLIC)
    assert len({q["qid"] for q in data}) == len(data) == 134
    for q in data:
        assert set(q)=={"qid","group","question","history","subset","eligible"}
        raw = ROOT/"vendor/who_when/Who&When"/q["subset"]/f'{int(q["qid"].rsplit("-",1)[1])}.json'
        original = json.loads(raw.read_bytes())
        assert all(q[k]==original[k] for k in ("question","history"))
        assert all(set(m)<={"role","name","content"} for m in q["history"])
        assert 4 <= len(q["eligible"]) <= 20 and q["eligible"]==sorted(set(q["eligible"]))
        assert all(1 <= int(s[1:]) <= len(q["history"]) for s in q["eligible"])
        assert min(map(len, halves(q["eligible"]))) >= 2
    write(out/"public_inputs.jsonl", data)
    write(out/"first_prompts.jsonl", [dict(qid=q["qid"], messages=messages(q,q["eligible"])) for q in data])
    weight_file=PUBLIC.with_name("model.sha256")
    (out/"model.sha256").write_bytes(weight_file.read_bytes())
    kev = freeze_kev(out,data)
    protocol = dict(frozen_utc=now(), paper="https://proceedings.mlr.press/v267/zhang25cq.html",
        upstream="https://github.com/ag2ai/Agents_Failure_Attribution/blob/aeffbf5c88ad68c165d07fe182f49b49e38b8272/Automated_FA/Lib/local_model.py#L214-L313",
        upstream_lf_sha256=upstream_hash, traces=len(data), groups=len(set(q["group"] for q in data)),
        messages=sum(len(q["history"]) for q in data), original_eligible_count=Counter(len(q["eligible"]) for q in data),
        input="Full question and every public message on every call. Original one-based IDs. "
              "Only the common attribution panel's eligible steps can be selected. No reference answer or attribution label.",
        adaptation="Follow the chronological binary split and branch recursion. Unlike the original CLI, supply full "
                   "history rather than just the current segment. Omit the task answer, list eligible IDs and both groups. "
                   "Greedy non-thinking Qwen3-8B replaces sampled local generation.",
        rule="Round 1 is the sole preselected intermediate comparison. For odd K the earlier half has one more. "
             "Separately recurse to one step without KEV guidance. Never pick the best depth retrospectively.",
        parser="Trim and lowercase. First matching substring in priority [upper half, lower half]. "
               "Otherwise fall back to upper half, flagged. Abort on inference failure. No resampling.",
        selector="Qwen/Qwen3-8B", revision=QWEN, generation=GENERATION, thinking=False,
        max_context=CONTEXT, system=SYSTEM, prompt=PROMPT, source_sha256=sha(PUBLIC), kev=kev,
        files={f:sha(out/f) for f in ["public_inputs.jsonl","first_prompts.jsonl","model.sha256"]},
        runner_sha256=sha(Path(__file__)),panels_script_sha256=sha(Path(__file__).with_name("abcd_a_panels.py")))
    write(out/"protocol.json",protocol)
    print(sha(out/"protocol.json"),json.dumps(protocol,ensure_ascii=False))


def frozen(out):
    p=json.loads((out/"protocol.json").read_bytes())
    assert p["runner_sha256"]==sha(Path(__file__)) and p["revision"]==QWEN and p["generation"]==GENERATION
    assert p["files"]=={f:sha(out/f) for f in p["files"]}
    data=rows(out/"public_inputs.jsonl")
    assert rows(out/"first_prompts.jsonl")==[dict(qid=q["qid"],messages=messages(q,q["eligible"])) for q in data]
    return data,sha(out/"protocol.json")


def run(out, model, gpu):
    # Local, single-GPU vLLM. No network service or external requests.
    data, seal = frozen(out)
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                      VLLM_USE_V1="0",OMP_NUM_THREADS="2")
    import torch, transformers, vllm
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    expected = dict(reversed(line.split()) for line in (out/"model.sha256").read_text().splitlines() if line)
    assert all(sha(model/f)==h for f,h in expected.items())
    assert torch.cuda.device_count()==1
    options=dict(dtype="bfloat16", max_model_len=CONTEXT, enforce_eager=True, seed=42, max_num_seqs=32,
                 enable_chunked_prefill=True,max_num_batched_tokens=2048,gpu_memory_utilization=0.93)
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    llm=LLM(model=str(model),**options)
    identity=dict(model_files=expected, protocol_sha256=seal, host=socket.gethostname(), gpu=gpu,
                  device=torch.cuda.get_device_name(0), torch=torch.__version__, transformers=transformers.__version__,
                  vllm=vllm.__version__, engine=options)
    write(out/"selector_setup.json", identity)
    current={q["qid"]:q["eligible"] for q in data}
    qmap={q["qid"]:q for q in data}
    for depth in range(1,7):
        active=[qid for qid,r in current.items() if len(r)>1]
        if not active:
            break
        path=out/f"round_{depth}.jsonl"
        batch=[messages(qmap[qid], current[qid]) for qid in active]
        if not path.exists():
            prompts=[tok.apply_chat_template(msg,add_generation_prompt=True,tokenize=False,enable_thinking=False)
                     for msg in batch]
            token_ids=[tok.encode(p,add_special_tokens=False) for p in prompts]
            assert all(0 < len(ids) <= CONTEXT-GENERATION["max_tokens"] for ids in token_ids)
            start=time.perf_counter()
            answers=llm.generate([{"prompt_token_ids":ids} for ids in token_ids],
                                 SamplingParams(**GENERATION), use_tqdm=False)
            result=[]
            for qid,msg,ids,ans in zip(active,batch,token_ids,answers,strict=True):
                assert list(ans.prompt_token_ids)==ids and len(ans.outputs)==1
                reply=ans.outputs[0]
                result.append(dict(qid=qid,depth=depth,order=current[qid],protocol_sha256=seal,
                                   message_sha256=digest(encode(msg)),input_ids_sha256=digest(encode(ids)),
                                   prompt_tokens=len(ids),output_ids=list(reply.token_ids),finish=reply.finish_reason,
                                   response=reply.text))
            write(path,result)
            print(now(),"depth",depth,"n",len(active),"seconds",round(time.perf_counter()-start,1),flush=True)
        for qid,msg,row in zip(active,batch,rows(path),strict=True):
            assert qid==row["qid"] and row["protocol_sha256"]==seal and digest(encode(msg))==row["message_sha256"]
            chosen,_=parse(row["response"],row["finish"])
            current[qid]=halves(current[qid])[int(chosen=="lower half")]
    assert all(len(r)==1 for r in current.values())
    audit(out)


def audit(out):
    data, seal=frozen(out)
    assert json.loads((out/"selector_setup.json").read_bytes())["protocol_sha256"]==seal
    pending={q["qid"]:q["eligible"] for q in data}
    qmap={q["qid"]:q for q in data}
    paths={i:[] for i in pending}
    tokens,counts,artifacts=[],[],{}
    for depth in range(1,7):
        active=[i for i,r in pending.items() if len(r)>1]
        if not active:
            break
        path=out/f"round_{depth}.jsonl"
        artifacts[path.name]=sha(path)
        for i,row in zip(active,rows(path),strict=True):
            span=pending[i]
            assert row["qid"]==i and row["order"]==span and row["depth"]==depth and row["protocol_sha256"]==seal
            assert digest(encode(messages(qmap[i],span)))==row["message_sha256"]
            assert 0<row["prompt_tokens"]<=CONTEXT-GENERATION["max_tokens"] and len(row["output_ids"])<=64
            tokens.append(row["prompt_tokens"])
            chosen,kind=parse(row["response"],row["finish"])
            # Independent zero-based inclusive split, as in the official implementation.
            mid=(len(span)-1)//2
            keep=span[:mid+1] if chosen=="upper half" else span[mid+1:]
            assert 0<len(keep)<len(span) and (depth!=1 or len(keep)>=2)
            paths[i].append(dict(depth=depth,order=span,chosen=chosen,parser=kind,keep=keep))
            pending[i]=keep
            counts.append(kind)
    assert all(len(order)==1 for order in pending.values())
    records=[dict(qid=i,first=steps[0]["keep"],terminal=pending[i],path=steps) for i,steps in paths.items()]
    write(out/"paths.jsonl",records)
    summary=dict(protocol_sha256=seal,inputs=len(records),calls=len(tokens),parser=Counter(counts),
                 depth=Counter(len(s) for s in paths.values()),first_size=Counter(len(r["first"]) for r in records),
                 first_parser=Counter(s[0]["parser"] for s in paths.values()),
                 first_choices=Counter(s[0]["chosen"] for s in paths.values()),token_range=[min(tokens),max(tokens)],
                 total_prompt_tokens=sum(tokens),round_sha256=artifacts,paths_sha256=sha(out/"paths.jsonl"))
    write(out/"selector_audit.json",summary)
    print(json.dumps(summary))
    return records


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare","run","audit"])
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--model",type=Path,default=Path("/data/fangc/models/Qwen3-8B"))
    parser.add_argument("--gpu")
    args=parser.parse_args()
    if args.action=="run":
        if not args.gpu or "," in args.gpu:
            parser.error("Specify one available GPU with --gpu")
        run(args.out,args.model,args.gpu)
    else:
        (prepare if args.action=="prepare" else audit)(args.out)
