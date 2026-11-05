"""Prepare public requests and train/dev supervision, never held-out labels."""
import collections
import json
from pathlib import Path
import sys
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder,build_request
from p2_common import body_hash
from p3_common import training_record,question_features
from prepare_p3_pilot import selected_labels,overlap_review
from p3f_common import OUT,FREEZE,PUBLIC,PRIVATE,source_hash


def main():
    assert not FREEZE.exists(),'immutable formal protocol already exists; do not regenerate inputs'
    cfg=yaml.safe_load((ROOT/'configs/p3_formal.yaml').read_text(encoding='utf-8'))
    original=read_json(ROOT/'data/splits/frozen_manifest.json')
    rows=list(read_jsonl(ROOT/'data/processed/traces.jsonl'));assert digest(rows)==original['public_hash']
    traces={r['trace_id']:r for r in rows}
    src=digest({p.relative_to(ROOT/'src').as_posix():sha256_file(p) for p in sorted((ROOT/'src/fa_exp').rglob('*.py'))})
    assert src==read_json(ROOT/'data/splits/p1_prompt_freeze.json')['source_hash']
    splits={s:read_json(ROOT/f'data/splits/{s}.json') for s in ['train','dev','test','framework_holdout','ww_locked','quarantine_ww_overlap']}
    groups={r['trace_id']:r['group_id'] for r in read_jsonl(ROOT/'data/splits/groups.jsonl')}
    reserved=sum([splits[s] for s in ['dev','test','framework_holdout','ww_locked','quarantine_ww_overlap']],[])
    findings,bad=overlap_review(traces,splits['train'],reserved,groups,.80)
    assert set(bad)==set(read_json(ROOT/'reports/P3_DATA_REVIEW.json')['additional_training_quarantine_ids'])
    splits['train']=[i for i in splits['train'] if i not in set(bad)]
    assert len(splits['train'])==1181 and [len(splits[s]) for s in ['dev','test','framework_holdout','ww_locked']]==[140,132,279,184]
    train_groups={groups[i] for i in splits['train']}
    assert not train_groups & {groups[i] for i in reserved if i in groups}
    labels=selected_labels(set(splits['train']+splits['dev']))
    prompt=yaml.safe_load((ROOT/'configs/p1_selected.yaml').read_text(encoding='utf-8'));enc=Encoder(ROOT/prompt['tokenizer_json'])
    OUT.mkdir(parents=True,exist_ok=True);PRIVATE.mkdir(parents=True,exist_ok=True)
    audits=[];records=[];hist=collections.Counter();label_errors=[]
    for split in ['train','dev','test','framework_holdout','ww_locked']:
        for i in splits[split]:
            request,info=build_request(traces[i],enc,prompt)
            assert info['input_tokens']<=cfg['max_input_tokens']
            if split=='ww_locked':
                prior=read_json(ROOT/f'results/p2_kev_ww_locked/requests/{i}.json')
                assert prior==request and body_hash(prior)==body_hash(request),'original184 request changed'
            write_json(PUBLIC/split/f'{i}.json',request)
            group=groups[i] if i in groups else 'ww_query:'+digest(question_features(traces[i]['task_query'])[0])
            audits.append(dict(trace_id=i,split=split,subset=traces[i]['subset'],group_id=group,request_sha256=body_hash(request),**info))
            if split=='train':
                rec=training_record(traces[i],labels[i],request,groups[i]);records.append(rec)
                hist[len(rec['questions']['decisive_step']['target'])]+=1
    write_jsonl(PRIVATE/'train1181.jsonl',records)
    write_jsonl(PRIVATE/'dev_labels.jsonl',[labels[i] for i in splits['dev']])
    write_jsonl(OUT/'input_audit.jsonl',audits)
    freeze=dict(status='frozen_before_formal_training',config=cfg,source_hash=source_hash(),p1_source_hash=src,
        prompt_config=prompt,original_manifest_sha256=sha256_file(ROOT/'data/splits/frozen_manifest.json'),
        splits={s:splits[s] for s in ['train','dev','test','framework_holdout','ww_locked']},
        train_sha256=sha256_file(PRIVATE/'train1181.jsonl'),dev_labels_sha256=sha256_file(PRIVATE/'dev_labels.jsonl'),
        input_audit_hash=digest(audits),additional_train_quarantine=bad,train_positive_count_histogram=dict(hist),
        heldout_labels_decoded=False,heldout_used_for_selection=False,p4_p5_enabled=False)
    write_json(FREEZE,freeze)
    print(json.dumps(dict(status=freeze['status'],counts={s:len(v) for s,v in freeze['splits'].items()},
        train_positive_count_histogram=dict(hist),max_input_tokens=max(r['input_tokens'] for r in audits),
        protocol_hash=digest(freeze)),indent=2))


if __name__=='__main__':main()
