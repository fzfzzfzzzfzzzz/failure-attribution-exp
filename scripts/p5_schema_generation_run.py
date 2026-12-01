"""Isolated Qwen4B task-schema extraction with whole-host protection and cleanup."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from p3f_common import ROOT
from fa_exp.io import read_json,write_json,sha256_file
from p5_schema_quotes import prompt,parse


def validate(plan):
    for name,h in plan['source'].items():
        if sha256_file(ROOT/'scripts'/name)!=h:raise ValueError('source differs: '+name)
    for case in plan['cases']:
        if hashlib.sha256(case['task'].encode()).hexdigest()!=case['task_sha256']:raise ValueError('public task changed')


def audit(plan_path,output):
    plan=read_json(plan_path);validate(plan)
    from transformers import AutoTokenizer
    manifest=read_json(ROOT/'models/qwen_p2_manifest.json')
    if manifest['revision']!=plan['model_revision']:raise ValueError('model revision changed')
    tokenizer=AutoTokenizer.from_pretrained(ROOT/manifest['path'],local_files_only=True)
    cases=[]
    for c in plan['cases']:
        rendered,ids=prompt(c['task'],tokenizer)
        if len(ids)+plan['max_new_tokens']>plan['budget']:raise ValueError('full fixed output allowance does not fit: '+c['trace_id'])
        cases.append({**c,'prompt_sha256':hashlib.sha256(rendered.encode()).hexdigest(),'input_tokens':len(ids)})
    output.mkdir(parents=True,exist_ok=False)
    audited={**plan,'cases':cases,'model_manifest_sha256':sha256_file(ROOT/'models/qwen_p2_manifest.json'),'unaudited_plan_sha256':sha256_file(plan_path)}
    write_json(output/'plan.json',audited)
    write_json(output/'audit.json',dict(plan_sha256=sha256_file(output/'plan.json'),cases=len(cases),maximum_input_tokens=max(c['input_tokens'] for c in cases),
        fixed_output_allowance=plan['max_new_tokens'],budget=plan['budget'],gpu_used=False,labels_read=False))
    print(json.dumps(read_json(output/'audit.json')))


def worker(plan_path,output):
    import importlib.metadata
    from fa_exp.security import install_audit_guard,landlock_read_allowlist,system_read_paths
    plan=read_json(plan_path);validate(plan);manifest=read_json(ROOT/'models/qwen_p2_manifest.json')
    if manifest['revision']!=plan['model_revision'] or sha256_file(ROOT/'models/qwen_p2_manifest.json')!=plan['model_manifest_sha256']:raise ValueError('manifest changed')
    model_path=ROOT/manifest['path']
    for f in manifest['files']:
        if sha256_file(model_path/f['file'])!=f['sha256']:raise ValueError('model file differs')
    os.environ.update(HF_HOME=str(ROOT/'.cache/huggingface'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TMPDIR=str(ROOT/'.cache/tmp'))
    install_audit_guard(ROOT,allow_subprocess=True)
    isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src',ROOT/'scripts',ROOT/'.cache',ROOT/'models',plan_path,output],required=True)
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig
    torch.manual_seed(42);torch.set_num_threads(8)
    if torch.cuda.device_count()!=1:raise RuntimeError('exactly one visible GPU required')
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    start=time.perf_counter();model=AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().to('cuda:0')
    metadata=dict(model_revision=manifest['revision'],manifest_sha256=plan['model_manifest_sha256'],isolation=isolation,
        model_load_seconds=time.perf_counter()-start,packages={k:importlib.metadata.version(k) for k in ('torch','transformers','tokenizers')},
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),dtype='bfloat16',attention='sdpa',thinking=False,
        sampling=False,per_request_kv_cache=True,cross_request_prefix_cache=False,concurrency=1)
    write_json(output/'model_metadata.json',metadata)
    config=GenerationConfig(do_sample=False,max_new_tokens=plan['max_new_tokens'],use_cache=True,
        eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    def infer(task):
        rendered,ids=prompt(task,tokenizer)
        if len(ids)+plan['max_new_tokens']>plan['budget']:raise ValueError('total token budget exceeded')
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        tensor=torch.tensor([ids],device='cuda:0')
        with torch.inference_mode():
            generated=model.generate(input_ids=tensor,attention_mask=torch.ones_like(tensor),generation_config=config,max_time=120,logits_to_keep=1)
        tokens=generated[0,len(ids):].tolist();del tensor,generated
        torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
        text=tokenizer.decode(tokens,skip_special_tokens=True);finished=bool(tokens and tokens[-1]==tokenizer.eos_token_id)
        parsed=parse(text,task) if finished else dict(json_valid=False,accepted=[],rejected=[],error='generation did not finish within fixed allowance/time')
        return dict(raw_text=text,generated_token_ids=tokens,finished=finished,parsed=parsed,
            prompt_sha256=hashlib.sha256(rendered.encode()).hexdigest(),task_sha256=hashlib.sha256(task.encode()).hexdigest(),
            usage=dict(input_tokens=len(ids),generated_tokens=len(tokens),total_tokens=len(ids)+len(tokens)),
            measurement=dict(model_wall_ms=elapsed,peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,isolation=isolation),provenance=metadata)
    warm=infer('Format the supplied labels in lowercase.');write_json(output/'warmup.json',warm)
    with (output/'predictions.jsonl').open('x',encoding='utf8') as stream:
        for i,c in enumerate(plan['cases']):
            result=infer(c['task'])
            if result['prompt_sha256']!=c['prompt_sha256'] or result['usage']['input_tokens']!=c['input_tokens']:raise ValueError('audited prompt changed')
            stream.write(json.dumps(dict(trace_id=c['trace_id'],response=result,latency_ms=result['measurement']['model_wall_ms']))+'\n');stream.flush()
            print(f'{i+1}/{len(plan["cases"])} {c["trace_id"]} accepted={len(result["parsed"]["accepted"])} finished={result["finished"]}',flush=True)


def supervise(plan_path,output,expected_sha):
    import fcntl
    import signal
    import subprocess
    from p3f_run import utc,foreign_gpu_pids
    from run_p2 import children,gpu_rows,spawn,terminate_own_children
    plan=read_json(plan_path);validate(plan)
    if sha256_file(plan_path)!=expected_sha:raise ValueError('audited plan hash differs')
    output.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'8','PYTHONUNBUFFERED':'1'}
    status=dict(status='stopped_with_error',plan_sha256=expected_sha,split=plan['split'])
    def stop(sig,_):raise SystemExit(f'supervisor received signal {sig}')
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM):signal.signal(sig,stop)
    signal.alarm(7200)
    try:
        with (ROOT/'.cache/p2_gpu0.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for i in range(2):
                processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=10).strip();gpus=gpu_rows()
                if processes or not all(int(r[2])>=21000 and int(r[3])<=5 for r in gpus):raise RuntimeError('host has active GPU work')
                if i==0:time.sleep(4)
            write_json(output/'gpu_before.json',dict(utc=utc(),gpus=gpus))
            try:
                with (output/'worker.log').open('x') as log:
                    child=spawn([sys.executable,str(Path(__file__).resolve()),'worker','--plan',str(plan_path),'--output',str(output)],env=env,stdout=log,stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        if foreign_gpu_pids(''):raise RuntimeError('host acquired foreign GPU work')
                        time.sleep(2)
                    if child.returncode:raise RuntimeError('worker failed; see worker.log')
            finally:terminate_own_children()
        status.update(status='completed_model_calls',prediction_sha256=sha256_file(output/'predictions.jsonl'),actual_model_calls=len(plan['cases']))
    except BaseException as exc:status['error']=f'{type(exc).__name__}: {exc}';raise
    finally:
        signal.alarm(0);status.update(utc=utc(),own_live_children=[c.pid for c in children if c.poll() is None])
        write_json(output/'status.json',status);write_json(output/'gpu_after.json',dict(utc=utc(),gpus=gpu_rows(),own_live_children=status['own_live_children']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('audit','run','worker'));p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--plan-sha256')
    a=p.parse_args()
    if a.phase=='audit':audit(a.plan.resolve(),a.output.resolve())
    elif a.phase=='worker':worker(a.plan.resolve(),a.output.resolve())
    else:supervise(a.plan.resolve(),a.output.resolve(),a.plan_sha256)
