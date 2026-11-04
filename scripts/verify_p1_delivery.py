"""Offline acceptance verification. No model, service, training or data mutation."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from fa_exp.io import read_json,read_jsonl,write_json,sha256_file,digest
from fa_exp.prompts.build import Encoder,build_request


def main():
    status=read_json(ROOT/'results/p1_pipeline_status.json')
    assert status['status']=='completed' and not status['fine_tuning_executed']
    version=status['primary_version'];freeze=read_json(ROOT/'data/splits/p1_prompt_freeze.json')
    source_hash=digest({p.relative_to(ROOT/'src').as_posix():sha256_file(p) for p in sorted((ROOT/'src/fa_exp').rglob('*.py'))})
    assert source_hash==freeze['source_hash']
    traces={t['trace_id']:t for t in read_jsonl(ROOT/'data/processed/traces.jsonl')}
    ids=read_json(ROOT/'data/splits/ww_locked.json')
    assert len(ids)==184 and len(set(ids))==184
    frozen=read_json(ROOT/'data/splits/frozen_manifest.json')
    assert digest(list(traces.values()))==frozen['public_hash']
    for f in frozen['ww_files']:assert sha256_file(ROOT/f['path'])==f['sha256'],f['path']
    private=ROOT/'data/private_labels/labels.jsonl'
    assert sha256_file(private)==sha256_file(ROOT/'data/private_labels/canonical-v1_labels.jsonl')
    integrity=read_json(ROOT/'reports/eligibility_v2_integrity.json')
    assert all(v for v in integrity.values() if isinstance(v,bool))
    checks=[];primary=None
    for order in [None,42,43]:
        directory=ROOT/f'results/p1_ww_locked_{version}{"_order"+str(order) if order is not None else ""}'
        manifest=read_json(directory/'run_manifest.json');cfg=manifest['config']
        assert digest(cfg)==freeze['config_hash'] and manifest['source_hash']==source_hash
        assert manifest['identity']['trace_hash']==digest([traces[i] for i in ids])
        rows=list(read_jsonl(directory/'predictions.jsonl'))
        assert len(rows)==184 and {r['trace_id'] for r in rows}==set(ids)
        enc=Encoder(ROOT/cfg['tokenizer_json'])
        for r in rows:
            assert r['valid_output'] and r['error'] is None and r['request_count']==1
            assert r['selection_strategy']=='direct' and r['input_tokens']<=8192
            assert not any(k.startswith('gold_') for k in r)
            t=traces[r['trace_id']];by={s['step_id']:s for s in t['steps']}
            assert r['pred_agent_id']==by[r['pred_step_id']]['agent_id']
            candidates=[s['step_id'] for s in t['steps'] if s['candidate'] and s['agent_id']]
            actual=read_json(directory/'requests'/f"{r['trace_id']}-1.json")
            expected,info=build_request(t,enc,cfg,candidates,order)
            # JSON serialization equality also checks dictionary insertion order.
            assert json.dumps(actual,ensure_ascii=False)==json.dumps(expected,ensure_ascii=False)
            q=r['request_records'][0];answer=q['response']
            assert answer['provenance']['wrapper_sha256']==sha256_file(ROOT/'scripts/serve_kev.py')
            assert answer['usage']['input_tokens']==info['input_tokens']==r['input_tokens']
            result=answer['answers']['decisive_step']
            assert result['choice']==r['pred_step_id'] and set(result['probabilities'])==set(candidates)
            assert abs(sum(result['probabilities'].values())-1)<.01
        scored=list(read_jsonl(directory/'scored_predictions_actor_ids.jsonl'))
        derived=list(read_jsonl(directory/'predictions_actor_ids.jsonl'))
        assert all(a['pred_step_id']==b['pred_step_id'] and a['latency_ms']==b['latency_ms'] for a,b in zip(rows,derived))
        checks.append(dict(order_seed=order,n=len(rows),all_saved_requests_reconstructed_exactly=True,
            original_predictions_sha256=sha256_file(directory/'predictions.jsonl'),
            agent_correct=sum(r['agent_correct'] for r in scored),step_correct=sum(r['step_correct'] for r in scored),joint_correct=sum(r['joint_correct'] for r in scored)))
        if order is None:primary=directory
    export=ROOT/'results/p1_kev_zeroshot_final'
    assert sha256_file(export/'inference_predictions_original.jsonl')==sha256_file(primary/'predictions.jsonl')
    assert sha256_file(export/'predictions.jsonl')==sha256_file(primary/'predictions_actor_ids.jsonl')
    assert (export/'metrics.csv').exists()
    assert '40 passed, 1 skipped' in (ROOT/'results/environment/pytest_final.log').read_text()
    result=dict(status='passed_offline_verification',
        source_hash=source_hash,source_and_frozen_configuration_unchanged=True,
        original_who_files_unchanged=True,private_labels_unchanged_from_v1=True,
        all_saved_requests_reconstructed_exactly=True,model_requests_in_this_verification=0,
        orders=checks,posthoc_agent_identity_correction=True,fine_tuning_executed=False)
    destination=ROOT/'results/p1_acceptance_verification.json'
    if destination.exists():assert read_json(destination)==result,'previous acceptance record differs'
    else:write_json(destination,result)
    print('P1 offline acceptance passed: 552 saved requests reconstructed; original data, labels, source and predictions preserved.')


if __name__=='__main__':main()
