"""CPU-only I115 prompt audit with officially hash-matched local tokenizer files."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file
from p5_schema_quotes import prompt
from p5_schema_generation_run import validate


def audit(plan_path,output):
    plan=read_json(plan_path);validate(plan)
    official_path=ROOT/'models/qwen_p2_source.json';official=read_json(official_path)
    if official['repo']!='Qwen/Qwen3.5-4B' or official['revision']!=plan['model_revision']:
        raise ValueError('official pinned source differs')
    cached=ROOT/'.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a'
    names=('tokenizer.json','tokenizer_config.json','chat_template.jinja','vocab.json','merges.txt','config.json')
    contents={};verification=[]
    for name in names:
        source=ROOT/'.cache/qwen_p2_metadata/config.json' if name=='config.json' else cached/name
        data=source.read_bytes();meta=next(m for m in official['siblings'] if m['rfilename']==name)
        if len(data)!=meta['size']:raise ValueError('official size differs: '+name)
        kind='sha256' if 'lfs' in meta else 'git_blob_sha1'
        actual=hashlib.sha256(data).hexdigest() if 'lfs' in meta else hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        expected=meta['lfs']['sha256'] if 'lfs' in meta else meta['blobId']
        if actual!=expected:raise ValueError('official file hash differs: '+name)
        contents[name]=data
        verification.append(dict(file=name,source_path=source.relative_to(ROOT).as_posix(),bytes=len(data),
                                 official_hash_type=kind,official_hash=expected,sha256=hashlib.sha256(data).hexdigest()))
    output.mkdir(parents=True,exist_ok=False);tokenizer_dir=output/'tokenizer';tokenizer_dir.mkdir()
    for name,data in contents.items():(tokenizer_dir/name).write_bytes(data)
    # Import only after all local files match the pinned 4B source. This is a
    # tokenizer-only environment, not a deployment or verification of weights.
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_dir,local_files_only=True)
    rows=[]
    for c in plan['cases']:
        rendered,ids=prompt(c['task'],tokenizer)
        rows.append(dict(trace_id=c['trace_id'],task_sha256=c['task_sha256'],
            prompt_sha256=hashlib.sha256(rendered.encode()).hexdigest(),input_tokens=len(ids),
            total_with_fixed_output_allowance=len(ids)+plan['max_new_tokens'],
            within_budget=len(ids)+plan['max_new_tokens']<=plan['budget']))
    write_jsonl(output/'prompt_audit.jsonl',rows)
    report=dict(source_sha256=sha256_file(__file__),unaudited_plan_sha256=sha256_file(plan_path),
        official_metadata_sha256=sha256_file(official_path),model_revision=plan['model_revision'],
        tokenizer_files=verification,packages={n:importlib.metadata.version(n) for n in ('transformers','tokenizers','jinja2')},
        cases=len(rows),all_within_budget=all(r['within_budget'] for r in rows),maximum_input_tokens=max(r['input_tokens'] for r in rows),
        fixed_output_allowance=plan['max_new_tokens'],budget=plan['budget'],gpu_used=False,new_model_calls=0,
        checkpoint_weights_verified=False,remote_model_manifest_verified=False,
        scope='Actual local CPU tokenizer/chat-template audit only. Does not replace the frozen remote model-manifest audit or demonstrate schema generation. Compare every prompt hash and token count with remote audit before GPU inference. No task/selection/prompt changes.')
    write_json(output/'audit.json',report);print(json.dumps(report,indent=2))
    if not report['all_within_budget']:raise ValueError('some fixed output allowances do not fit; no automatic truncation applied')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();audit(a.plan,a.output)
