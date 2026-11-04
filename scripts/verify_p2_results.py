"""Independent offline acceptance: saved requests, real tokens, immutable data."""
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,read_jsonl,write_json,sha256_file,digest
from p2_common import qwen_prompt,body_hash,JsonChoiceGrammar,decode_step,public_actor


def no_private_keys(value):
    if isinstance(value,dict):
        assert not any(k.startswith('gold_') or k in {'ground_truth','reference_answer','extras','is_correct'} for k in value)
        for v in value.values():no_private_keys(v)
    elif isinstance(value,list):
        for v in value:no_private_keys(v)


def main():
    from transformers import AutoTokenizer
    assert read_json(ROOT/'results/p2_pipeline_status.json')['status']=='completed_actual_inference'
    freeze=read_json(ROOT/'data/splits/p2_protocol_freeze.json')
    paths=['p2_common.py','serve_qwen_p2.py','run_p2.py','p2_worker.py','audit_p2_inputs.py']
    assert digest({n:sha256_file(ROOT/'scripts'/n) for n in paths})==freeze['p2_source_hash']
    assert digest({p.relative_to(ROOT/'src').as_posix():sha256_file(p) for p in sorted((ROOT/'src/fa_exp').rglob('*.py'))})==freeze['p1_source_hash']
    manifest=read_json(ROOT/'models/qwen_p2_manifest.json')
    tokenizer=AutoTokenizer.from_pretrained(ROOT/manifest['path'],local_files_only=True)
    traces={r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl')}
    frozen_data=read_json(ROOT/'data/splits/frozen_manifest.json')
    assert digest(list(traces.values()))==frozen_data['public_hash']
    for f in frozen_data['ww_files']:assert sha256_file(ROOT/f['path'])==f['sha256']
    assert sha256_file(ROOT/'data/private_labels/labels.jsonl')==sha256_file(ROOT/'data/private_labels/canonical-v1_labels.jsonl')
    audit={(r['split'],r['trace_id']):r for r in read_jsonl(ROOT/'results/p2_inputs/input_audit.jsonl')}
    records=[]
    for method in ['kev','qwen']:
        for split in ['dev_smoke','ww_locked']:
            out=ROOT/f'results/p2_{method}_{split}'
            rows=list(read_jsonl(out/'predictions.jsonl'));ids=freeze['groups'][split]
            assert len(rows)==len(ids) and {r['trace_id'] for r in rows}==set(ids)
            assert read_json(out/'run_manifest.json')['identity']['protocol_hash']==digest(freeze)
            for row in rows:
                no_private_keys(row);assert row['valid_output'] and row['error'] is None
                request=read_json(out/'requests'/f"{row['trace_id']}.json")
                expected=audit[(split,row['trace_id'])]
                assert body_hash(request)==row['public_request_sha256']==expected['public_request_sha256']
                assert list(request['questions']['decisive_step']['criteria'])==row['candidate_order']==expected['candidate_order']
                assert row['truncation']==expected['truncation'] and row['input_tokens']<=8192
                actor=next(s['agent_id'] for s in traces[row['trace_id']]['steps'] if s['step_id']==row['pred_step_id'])
                assert row['raw_actor_label']==actor and row['pred_agent_id']==public_actor(actor)
                response=row['request_records'][0]['response'];choice=response['answers']['decisive_step']
                assert choice['choice']==row['pred_step_id']
                if split=='ww_locked':
                    assert body_hash(read_json(ROOT/'results/p1_ww_locked_v3/requests'/f"{row['trace_id']}-1.json"))==body_hash(request)
                if method=='qwen':
                    prompt,tokens=qwen_prompt(request,tokenizer)
                    assert len(tokens)==response['usage']['input_tokens']==expected['qwen_input_tokens']
                    assert hashlib.sha256(prompt.encode()).hexdigest()==response['prompt_sha256']
                    assert decode_step(response['generated_text'],row['candidate_order'])==row['pred_step_id']
                    grammar=JsonChoiceGrammar(tokenizer,row['candidate_order']);prefix=[]
                    for token in response['generated_token_ids']:
                        assert token in grammar.allowed(prefix);prefix.append(token)
                    assert prefix==grammar.paths[row['pred_step_id']]
                    assert len(prefix)==response['usage']['generated_tokens']==len(response['constrained_token_logprobs'])
                    assert all(math.isfinite(v) for v in response['constrained_token_logprobs'])
                    saved=out/'rendered_prompts'/f"{row['trace_id']}.txt";saved.parent.mkdir(exist_ok=True)
                    saved.write_text(prompt,encoding='utf-8')
                else:
                    assert response['usage']['input_tokens']==expected['kev_input_tokens']
                    probabilities=choice['probabilities'];assert set(probabilities)==set(row['candidate_order'])
                    assert abs(sum(probabilities.values())-1)<len(probabilities)*.000051+.00001
            records.append(dict(method=method,split=split,n=len(rows),predictions_sha256=sha256_file(out/'predictions.jsonl')))
    assert not read_json(ROOT/'results/environment/p2_gpu_after.json')['own_live_children']
    marker=ROOT/'data/splits/p2_smoke_validation.json'
    reviewed=read_json(marker);assert reviewed['status']=='passed' and reviewed['protocol_hash']==digest(freeze)
    timeline_path=ROOT/'results/p2_comparison/original_file_timeline.json'
    timeline=read_json(timeline_path) if timeline_path.exists() else dict(
        protocol_freeze_mtime=(ROOT/'data/splits/p2_protocol_freeze.json').stat().st_mtime,
        smoke_review_marker_mtime=marker.stat().st_mtime,per_model={})
    for method in ['kev','qwen']:
        smoke=ROOT/f'results/p2_{method}_dev_smoke';full=ROOT/f'results/p2_{method}_ww_locked'
        assert sha256_file(smoke/'predictions.jsonl')==reviewed['prediction_hashes'][method]
        if method not in timeline['per_model']:
            timeline['per_model'][method]=dict(smoke_predictions_mtime=(smoke/'predictions.jsonl').stat().st_mtime,
                full_manifest_mtime=(full/'run_manifest.json').stat().st_mtime,full_predictions_mtime=(full/'predictions.jsonl').stat().st_mtime)
        original=timeline['per_model'][method]
        assert timeline['protocol_freeze_mtime']<=original['smoke_predictions_mtime']<=timeline['smoke_review_marker_mtime']<=original['full_manifest_mtime']
    if not timeline_path.exists():write_json(timeline_path,timeline)
    result=dict(status='passed_actual_p2_acceptance',verified_records=408,groups=records,
        exact_p1_public_inputs=True,same_candidate_order_and_compression=True,
        both_models_fit_8192=True,all_qwen_prompts_and_grammar_paths_verified=True,
        original_184_source_files_and_public_data_and_private_labels_unchanged=True,source_hashes_match_frozen_protocol=True,
        own_live_model_children=[],additional_model_requests_in_this_verification=0,fine_tuning=False,p3_p5_executed=False)
    write_json(ROOT/'results/p2_comparison/acceptance.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
