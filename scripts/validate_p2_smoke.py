"""Offline 20-dev review before any locked-test predictions; no model calls."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,read_jsonl,write_json,sha256_file,digest
from fa_exp.eval.score import score_pair,summary
from p2_common import public_actor


def main():
    assert read_json(ROOT/'results/p2_pipeline_status.json')['status']=='completed_smoke_only'
    assert not list((ROOT/'results').glob('p2_*_ww_locked/predictions.jsonl')),'review must precede locked predictions'
    freeze=read_json(ROOT/'data/splits/p2_protocol_freeze.json');ids=freeze['groups']['dev_smoke']
    traces={r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl')}
    labels={r['trace_id']:r for r in read_jsonl(ROOT/'data/private_labels/labels.jsonl')}
    audit={(r['split'],r['trace_id']):r for r in read_jsonl(ROOT/'results/p2_inputs/input_audit.jsonl')}
    records={};hashes={}
    for method in ['qwen','kev']:
        path=ROOT/f'results/p2_{method}_dev_smoke/predictions.jsonl';rows=list(read_jsonl(path))
        assert len(rows)==20 and {r['trace_id'] for r in rows}==set(ids) and all(r['valid_output'] and not r['error'] for r in rows)
        positions=dict(first=0,last=0,interior=0);scored=[]
        for row in rows:
            order=row['candidate_order'];pred=row['pred_step_id']
            if pred==order[0]:positions['first']+=1
            elif pred==order[-1]:positions['last']+=1
            else:positions['interior']+=1
            assert row['input_tokens']==audit[('dev_smoke',row['trace_id'])][method+'_input_tokens']<=8192
            actor=next(s['agent_id'] for s in traces[row['trace_id']]['steps'] if s['step_id']==pred)
            assert row['pred_agent_id']==public_actor(actor)
            label=labels[row['trace_id']]
            assert set(label['gold_step_ids'])<=set(order) and label['gold_agent_ids']
            label={**label,'gold_agent_ids':[public_actor(a) for a in label['gold_agent_ids']]}
            scored.append({**row,**score_pair(row,label)})
        assert max(positions.values())<19,'degenerate endpoint/interior collapse: inspect non-test outputs before full'
        records[method]=dict(overall=summary(scored),position_counts=positions,all_ids_and_tokens_match=True)
        hashes[method]=sha256_file(path)
    old={r['trace_id']:r for r in read_jsonl(ROOT/'results/p1_dev_v3_n100/predictions.jsonl')}
    kev=list(read_jsonl(ROOT/'results/p2_kev_dev_smoke/predictions.jsonl'))
    agreement=sum(old[r['trace_id']]['pred_step_id']==r['pred_step_id'] for r in kev)/20
    result=dict(status='passed_before_locked_run',n_per_model=20,dev_metrics=records,
        kev_step_agreement_with_p1_dev=agreement,protocol_hash=digest(freeze),
        no_locked_predictions_exist=True,no_prompt_or_parameter_selection_from_accuracy=True,
        inference_predictions_sha256=hashes,model_requests_in_this_review=0)
    write_json(ROOT/'results/p2_smoke_review.json',result)
    write_json(ROOT/'data/splits/p2_smoke_validation.json',dict(status='passed',protocol_hash=digest(freeze),prediction_hashes=hashes,n_per_model=20))
    print(__import__('json').dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
