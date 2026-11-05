"""Read-only local acceptance; does not rewrite any delivered artifact."""
from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,read_jsonl,sha256_file,digest
from fa_exp.eval.score import score_pair
from p2_common import public_actor,body_hash
from p3_common import p3_source_hash


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--metadata-only',action='store_true');args=parser.parse_args()
    manifest=read_json(ROOT/('results/p3_metadata_delivery_files.json' if args.metadata_only else 'results/p3_delivery_files.json'))
    inventory={f['path']:f for f in read_json(ROOT/'results/p3_pilot/remote_checkpoint_inventory.json')['files']} if args.metadata_only else {}
    for entry in manifest['files']:
        path=ROOT/entry['path'];assert path.stat().st_size==entry['bytes'] and sha256_file(path)==entry['sha256'],entry['path']
    out=ROOT/'results/p3_pilot';freeze=read_json(ROOT/'data/splits/p3_pilot_freeze.json');ids=freeze['dev_ids']
    assert p3_source_hash()==freeze['p3_source_hash']
    assert sha256_file(ROOT/'data/splits/frozen_manifest.json')==freeze['original_frozen_manifest_sha256']
    assert read_json(out/'status.json')['status']=='completed_actual_small_pilot'
    assert read_json(out/'acceptance.json')['status']=='passed_actual_small_pilot_acceptance'
    assert read_json(out/'native_contract.json')['freeze_hash']==digest(freeze)
    labels={r['trace_id']:r for r in read_jsonl(ROOT/'data/private_labels/p3_pilot/dev_labels.jsonl')};assert set(labels)==set(ids)
    comparison=read_json(out/'comparison.json');all_rows={}
    for arm in freeze['config']['evaluation_arms']:
        rows=list(read_jsonl(out/arm/'predictions.jsonl'));assert [r['trace_id'] for r in rows]==ids
        assert all(r['valid_output'] and not r['error'] and r['input_tokens']<=8192 for r in rows)
        correct=[]
        for r in rows:
            label=labels[r['trace_id']];label={**label,'gold_agent_ids':[public_actor(a) for a in label['gold_agent_ids']]}
            correct.append(score_pair(r,label))
            request=read_json(ROOT/f"data/processed/p3_pilot/dev/{r['trace_id']}.json")
            assert body_hash(request)==r['public_request_sha256'] and list(request['questions']['decisive_step']['criteria'])==r['candidate_order']
        for axis in ['agent','step','joint']:
            assert sum(r[axis+'_correct'] for r in correct)/len(ids)==comparison['metrics'][arm]['overall'][axis+'_accuracy']
        all_rows[arm]=rows
    for j in range(140):
        assert len({rows[j]['public_request_sha256'] for rows in all_rows.values()})==1
    for kind,n,steps in [('smoke',8,8),('pilot',128,16)]:
        train=read_json(out/f'{kind}_training.json');checkpoint=out/f'checkpoints/{kind}';native=read_json(checkpoint/'training_metrics.json')
        assert train['records_seen']==native['records_seen']==n and native['optimizer_steps']==steps
        assert native['rejected_records']==native['truncated_records']==0 and max(g['max'] for g in native['grad_norm'])>0
        for name,key in [('adapter_model.safetensors','adapter_sha256'),('head.pt','head_sha256')]:
            if args.metadata_only:assert inventory[f'results/p3_pilot/checkpoints/{kind}/{name}']['sha256']==train[key]
            else:assert sha256_file(checkpoint/name)==train[key]
    assert not read_json(ROOT/'results/environment/p3_gpu_after.json')['own_live_children']
    assert not comparison['formal_p3_completed'] and not comparison['independent_test_evaluated']
    print(dict(status='passed_read_only_local_p3_acceptance',verified_files=len(manifest['files']),dev_predictions=420,checkpoint_weights_local=not args.metadata_only,
        training_records=[8,128],formal_p3_completed=False,original_delivery_bytes_preserved=True))


if __name__=='__main__':main()
