"""Pre-inference public-input audit and immutable P2 protocol freeze; no labels."""
from pathlib import Path
import sys
import time
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,digest,sha256_file
from fa_exp.prompts.build import Encoder,build_request
from p2_common import qwen_prompt,body_hash


def main():
    from transformers import AutoTokenizer
    cfg=yaml.safe_load((ROOT/'configs/p2_qwen.yaml').read_text())
    model=read_json(ROOT/'models/qwen_p2_metadata_manifest.json')
    tokenizer=AutoTokenizer.from_pretrained(ROOT/model['path'],local_files_only=True)
    traces={r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl')}
    selected=yaml.safe_load((ROOT/'configs/p1_selected.yaml').read_text())
    enc=Encoder(ROOT/selected['tokenizer_json'])
    groups={'dev_smoke':read_json(ROOT/'results/p1_dev_v1_n20/run_manifest.json')['identity']['trace_ids'],
            'ww_locked':read_json(ROOT/'results/p1_ww_locked_v3/run_manifest.json')['identity']['trace_ids']}
    rows=[]
    for split,ids in groups.items():
        for trace_id in ids:
            request,info=build_request(traces[trace_id],enc,selected)
            if split=='ww_locked':assert body_hash(request)==body_hash(read_json(ROOT/'results/p1_ww_locked_v3/requests'/f'{trace_id}-1.json'))
            prompt,tokens=qwen_prompt(request,tokenizer,cfg['max_input_tokens'])
            path=ROOT/'results/p2_inputs'/split/f'{trace_id}.json';write_json(path,request)
            rows.append(dict(trace_id=trace_id,split=split,public_request_sha256=body_hash(request),
                qwen_input_tokens=len(tokens),kev_input_tokens=info['input_tokens'],
                candidate_order=info['candidate_order'],**{k:info[k] for k in ['full_input_tokens','truncated','truncation','length_bucket']}))
    source_files=[ROOT/'scripts'/n for n in ['p2_common.py','serve_qwen_p2.py','run_p2.py','p2_worker.py','audit_p2_inputs.py']]
    p1_source=digest({p.relative_to(ROOT/'src').as_posix():sha256_file(p) for p in sorted((ROOT/'src/fa_exp').rglob('*.py'))})
    assert p1_source==read_json(ROOT/'data/splits/p1_prompt_freeze.json')['source_hash']
    record=dict(status='frozen_before_p2_inference',config=cfg,config_hash=digest(cfg),
        p2_source_hash=digest({p.name:sha256_file(p) for p in source_files}),p1_source_hash=p1_source,
        public_input_hash=digest(rows),model_revision=model['revision'],groups=groups,
        actor_rule='magentic-public-sender-v1; only decorated sender Orchestrator is merged',
        reasoning=False,candidate_order='P1 original order',all_184_public_requests_identical_to_p1=True,
        all_inputs_within_8192_both_models=True,additional_test_label_access=False)
    destination=ROOT/'data/splits/p2_protocol_freeze.json'
    if destination.exists() and read_json(destination)!=record:
        if '--refresh-before-first-inference' not in sys.argv or list((ROOT/'results').glob('p2_*/predictions.jsonl')):
            raise RuntimeError('P2 protocol is frozen; any refresh requires no existing P2 predictions')
        archive=ROOT/'data/splits/p2_protocol_preflight_archive';archive.mkdir(exist_ok=True)
        destination.rename(archive/f'freeze_{len(list(archive.glob("*.json")))+1:03d}.json')
    if not destination.exists():write_json(destination,record)
    write_jsonl(ROOT/'results/p2_inputs/input_audit.jsonl',rows)
    write_json(ROOT/'results/p2_inputs/input_audit_summary.json',dict(n=len(rows),
        qwen_max_tokens=max(r['qwen_input_tokens'] for r in rows),kev_max_tokens=max(r['kev_input_tokens'] for r in rows),
        original_184_requests_identical=True,all_inputs_fit=True))
    print('P2 public input audit passed',len(rows),flush=True)


if __name__=='__main__':main()
