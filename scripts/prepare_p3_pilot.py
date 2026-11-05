"""Review frozen train/dev only; no held-out labels, answer text or tuning."""
import collections
import copy
import json
from pathlib import Path
import re
import sys
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder,build_request
from p3_common import question_features,public_file_ids,training_record,p3_source_hash


def selected_labels(wanted):
    labels={}
    with (ROOT/'data/private_labels/labels.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            found=re.search(r'"trace_id"\s*:\s*"([^"]+)"',line)
            if not found:raise ValueError('missing trace id')
            if found[1] not in wanted:continue
            row=json.loads(line)
            labels[row['trace_id']]={k:row[k] for k in ['trace_id','gold_agent_ids','gold_step_ids']}
    assert set(labels)==wanted
    return labels


def overlap_review(traces,train,reserved,groups,threshold):
    features={i:question_features(traces[i]['task_query']) for i in train+reserved}
    file_ids={i:public_file_ids(traces[i]['task_query']) for i in train+reserved}
    inverted=collections.defaultdict(set)
    files=collections.defaultdict(set)
    exact=collections.defaultdict(set)
    for i in reserved:
        norm,words=features[i];exact[norm].add(i)
        for word in words:inverted[word].add(i)
        for identity in file_ids[i]:files[identity].add(i)
    findings=[]
    for i in train:
        norm,a=features[i];possible=set(exact[norm])
        for word in a:possible.update(inverted.get(word,()))
        for identity in file_ids[i]:possible.update(files.get(identity,()))
        for j in sorted(possible):
            _,b=features[j];similarity=len(a&b)/len(a|b) if a|b else 1.
            shared=sorted(file_ids[i]&file_ids[j])
            if norm==features[j][0] or similarity>=threshold or shared:
                findings.append(dict(train_id=i,reserved_id=j,jaccard=similarity,shared_public_file_ids=shared,
                    exact_query=norm==features[j][0]))
    bad_groups={groups[r['train_id']] for r in findings}
    quarantine=[i for i in train if groups[i] in bad_groups]
    return findings,quarantine


def main():
    config=yaml.safe_load((ROOT/'configs/p3_pilot.yaml').read_text(encoding='utf-8'))
    assert config['training_enabled'] and not config['formal_full_train']
    source_hash=digest({p.relative_to(ROOT/'src').as_posix():sha256_file(p) for p in sorted((ROOT/'src/fa_exp').rglob('*.py'))})
    assert source_hash==read_json(ROOT/'data/splits/p1_prompt_freeze.json')['source_hash']
    public=list(read_jsonl(ROOT/'data/processed/traces.jsonl'));frozen=read_json(ROOT/'data/splits/frozen_manifest.json')
    assert digest(public)==frozen['public_hash']
    traces={r['trace_id']:r for r in public}
    splits={k:read_json(ROOT/f'data/splits/{k}.json') for k in ['train','dev','test','framework_holdout','ww_locked','quarantine_ww_overlap']}
    train,dev=splits['train'],splits['dev'];reserved=dev+splits['test']+splits['framework_holdout']+splits['ww_locked']+splits['quarantine_ww_overlap']
    assert len(train)==1185 and len(dev)==140 and not set(train)&set(reserved)
    group_rows=list(read_jsonl(ROOT/'data/splits/groups.jsonl'));groups={r['trace_id']:r['group_id'] for r in group_rows}
    group_splits=collections.defaultdict(set)
    for r in group_rows:group_splits[r['group_id']].add(r['split'])
    assert all(len(x)==1 for x in group_splits.values())
    findings,quarantine=overlap_review(traces,train,reserved,groups,config['near_duplicate_jaccard'])
    eligible=[i for i in train if i not in set(quarantine)]
    strata=collections.defaultdict(list)
    for i in eligible:
        assert traces[i]['dataset']=='who_when_pro' and not traces[i].get('skip_reason')
        strata[traces[i]['subset']].append(i)
    for rows in strata.values():rows.sort(key=lambda i:digest([config['seed'],'p3-pilot128-v1',i]))
    pilot=[];used=set()
    while len(pilot)<config['pilot_records']:
        count=len(pilot)
        for frame in sorted(strata):
            while strata[frame] and groups[strata[frame][0]] in used:strata[frame].pop(0)
            if strata[frame] and len(pilot)<config['pilot_records']:
                i=strata[frame].pop(0);pilot.append(i);used.add(groups[i])
        if len(pilot)==count:raise ValueError('not enough unique admissible train groups')
    labels=selected_labels(set(pilot+dev))
    selected=yaml.safe_load((ROOT/'configs/p1_selected.yaml').read_text(encoding='utf-8'));enc=Encoder(ROOT/selected['tokenizer_json'])
    audits=[];records=[];positive_counts=collections.Counter();by_id={}
    for split,ids in [('pilot_train',pilot),('dev',dev)]:
        for i in ids:
            request,info=build_request(traces[i],enc,selected)
            write_json(ROOT/f'data/processed/p3_pilot/{split}/{i}.json',request)
            audit=dict(trace_id=i,split=split,framework=traces[i]['subset'],**info)
            audits.append(audit);by_id[i]=audit
            if split=='pilot_train':
                rec=training_record(traces[i],labels[i],request,groups[i]);records.append(rec)
                positive_counts[len(rec['questions']['decisive_step']['target'])]+=1
    smoke=[]
    for frame in sorted({traces[i]['subset'] for i in pilot}):
        ordered=sorted([i for i in pilot if traces[i]['subset']==frame],key=lambda i:(by_id[i]['input_tokens'],i))
        smoke.extend([ordered[0],ordered[-1]])
    assert len(set(smoke))==config['smoke_records']
    private=ROOT/'data/private_labels/p3_pilot';private.mkdir(exist_ok=True)
    write_jsonl(private/'train128.jsonl',records)
    by_record={r['_meta']['id']:r for r in records};write_jsonl(private/'smoke8.jsonl',[by_record[i] for i in smoke])
    write_jsonl(private/'dev_labels.jsonl',[labels[i] for i in dev])
    report=dict(status='reviewed_before_training',original_train_n=len(train),dev_n=len(dev),pilot_n=len(pilot),smoke_n=len(smoke),
        additional_training_quarantine_n=len(quarantine),additional_training_quarantine_ids=quarantine,overlap_findings=findings,
        framework_counts=dict(collections.Counter(traces[i]['subset'] for i in pilot)),joint_positive_count_histogram=dict(positive_counts),
        training_target='uniform mass over all steps jointly accepted by agent and round/step annotations; scalar label is a native schema anchor only',
        original_frozen_splits_unchanged=True,test_or_holdout_labels_decoded=False,test_or_holdout_inference=False,
        original_success_trajectory_ids_available=False,residual_risk='query similarity and public file IDs cannot prove absence of semantic paraphrases',
        shared_file_id_policy='quarantine whole original training group; never edit reserved/test partitions',
        max_input_tokens=max(a['input_tokens'] for a in audits),train_long_n=sum(a['truncated'] for a in audits if a['split']=='pilot_train'))
    write_json(ROOT/'reports/P3_DATA_REVIEW.json',report);write_jsonl(ROOT/'results/p3_pilot/input_audit.jsonl',audits)
    if '--data-only' in sys.argv:
        print(json.dumps({k:v for k,v in report.items() if k not in ['overlap_findings','additional_training_quarantine_ids']},ensure_ascii=False,indent=2))
        return
    freeze=dict(status='frozen_small_pilot_before_training',config=config,config_hash=digest(config),p1_source_hash=source_hash,
        p3_source_hash=p3_source_hash(),train_ids=pilot,smoke_ids=smoke,dev_ids=dev,
        train_sha256=sha256_file(private/'train128.jsonl'),smoke_sha256=sha256_file(private/'smoke8.jsonl'),
        dev_labels_sha256=sha256_file(private/'dev_labels.jsonl'),input_audit_hash=digest(audits),review_hash=digest(report),
        original_frozen_manifest_sha256=sha256_file(ROOT/'data/splits/frozen_manifest.json'),
        heldout_prediction_or_training=False,formal_full_training=False)
    path=ROOT/'data/splits/p3_pilot_freeze.json'
    if path.exists():assert read_json(path)==freeze,'P3 pilot already frozen'
    else:write_json(path,freeze)
    print(json.dumps({k:v for k,v in report.items() if k not in ['overlap_findings','additional_training_quarantine_ids']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
