"""Read-only local verification of the eventual formal-P3 record delivery."""
import argparse
import json
from pathlib import Path
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from p3f_common import frozen,OUT,run_tag
from fa_exp.io import read_json,read_jsonl,sha256_file,digest
from fa_exp.eval.score import score_pair
from p2_common import public_actor


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args();manifest=read_json(ROOT/a.manifest)
    for item in manifest['files']:
        path=ROOT/item['path'];assert path.stat().st_size==item['bytes'] and sha256_file(path)==item['sha256'],item['path']
    f=frozen();state=read_json(OUT/'status.json')
    if state['status']!='completed_actual_formal_p3':
        print(json.dumps(dict(status='verified_diagnostics_not_completed',experiment_status=state['status'],files=len(manifest['files']))));return
    result=read_json(OUT/'final/metrics.json');selection=read_json(OUT/'selection.json');gate=read_json(OUT/'heldout_gate.json')
    assert gate['selection_sha256']==sha256_file(OUT/'selection.json') and result['protocol_hash']==digest(f)
    assert selection['selected_tags']==[run_tag(selection['selected_lr'],s) for s in [42,43,44]]
    inventory_record=read_json(OUT/'remote_checkpoint_inventory.json')
    inventory=inventory_record['checkpoints']
    for lr in f['config']['learning_rates']:
        for seed in f['config']['seeds']:
            tag=run_tag(lr,seed);trained=read_json(OUT/'training'/tag/'completed.json')
            assert trained['records_seen']==1181 and trained['optimizer_steps']==148
            weights={p['name']:p['sha256'] for p in inventory[tag]['files']}
            assert weights['adapter_model.safetensors']==trained['adapter_sha256'] and weights['head.pt']==trained['head_sha256']
    attempted=0
    for split in f['config']['test_splits']:
        values={}
        for tag in ['zs_unmerged',*selection['selected_tags']]:
            dest=OUT/'evaluation'/tag/split;rows=list(read_jsonl(dest/'predictions.jsonl'));scored=list(read_jsonl(dest/'scored_predictions.jsonl'))
            assert [r['trace_id'] for r in rows]==f['splits'][split] and len(scored)==len(rows)
            counts={axis:0 for axis in ['agent','step','joint']}
            for raw,gold in zip(rows,scored):
                label={k:gold[k] for k in ['gold_agent_ids','gold_step_ids']};truth=score_pair(raw,label)
                assert all(truth[k]==gold[k] for k in truth)
                for axis in counts:counts[axis]+=truth[axis+'_correct']
            values[tag]={axis:n/len(rows) for axis,n in counts.items()}
            for axis,value in values[tag].items():assert value==result['splits'][split]['per_run'][tag]['overall'][axis+'_accuracy']
            attempted+=len(rows)
        for axis in ['agent','step','joint']:
            expected=result['splits'][split]['ft_mean_std'][axis]
            assert statistics.mean(values[t][axis] for t in selection['selected_tags'])==expected['mean']
    assert attempted==2380 and not read_json(OUT/'resource_after_models.json')['own_live_children']
    print(json.dumps(dict(status='passed_read_only_formal_delivery_acceptance',files=len(manifest['files']),heldout_predictions=attempted,
        training_runs=6,checkpoint_weights_host=inventory_record['host'],formal_p3_completed=True)))


if __name__=='__main__':main()
