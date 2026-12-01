"""Independent training-group replication of the fixed-candidate source deletion pilot."""
import argparse
from itertools import permutations
from statistics import mean, median

from paper_source_deletion import ARMS, BLIND, FEATURES, TARGET as PILOT, body_ranges, locate, omit
from p3f_common import ROOT, OUT, frozen
from p2_common import body_hash
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.prompts.build import Encoder

CONFIG = ROOT/'configs/paper_source_deletion_replication.json'
DEST = ROOT/'results/paper_source_deletion_v2'


def describe(rows, threshold):
    diffs=[r['difference'] for r in rows]
    return dict(n=len(rows), mean=mean(diffs), median=median(diffs), positive=sum(x>0 for x in diffs),
                negative=sum(x<0 for x in diffs), material_positive=sum(x>=threshold for x in diffs),
                material_negative=sum(x<=-threshold for x in diffs), key_flip=sum(r['key_flip'] for r in rows),
                control_flip=sum(r['control_flip'] for r in rows),
                a_to_b=sum(r['responses']['original']['choice']==r['a'] and r['responses']['key_deleted']['choice']==r['b'] for r in rows),
                flip_to_third=sum(r['key_flip'] and r['responses']['key_deleted']['choice'] not in (r['a'],r['b']) for r in rows))


def audit_old():
    meta=read_json(PILOT/'summary.json')
    if meta['case_results_sha256']!=sha256_file(PILOT/'case_results.jsonl'):
        raise ValueError('first pilot result checksum mismatch')
    rows=sorted(read_jsonl(PILOT/'case_results.jsonl'),key=lambda r:r['difference'],reverse=True)
    focus=[r for r in rows if r['difference']<0 or
           (r['key_flip'] and r['responses']['key_deleted']['choice'] not in (r['a'],r['b']))]
    return dict(pilot_sha256=meta['case_results_sha256'],all=describe(rows,.05),
                removed=[(r['trace_id'],r['difference']) for r in rows[:2]],remaining=describe(rows[2:],.05),
                remaining_cases=[(r['trace_id'],r['difference']) for r in rows[2:]],focus=focus)


def freeze():
    cfg=read_json(CONFIG)
    protocol=frozen()
    enc=Encoder(ROOT/protocol['prompt_config']['tokenizer_json'])
    blind=read_json(BLIND/'manifest.json')
    if sha256_file(BLIND/'key.json')!=blind['key_sha256'] or sha256_file(FEATURES/'train_public_views.jsonl')!=blind['views_sha256']:
        raise ValueError('blind roster or public training views changed')
    excluded={r['group_id'] for r in read_json(BLIND/'key.json').values()}
    excluded.update(r['group_id'] for r in read_jsonl(PILOT/'design.jsonl'))
    indices={r['trace_id']:(r['group_id'],r['path_request_sha256']) for r in read_jsonl(FEATURES/'train_features.jsonl')
             if r['group_id'] not in excluded and r['route']=='review'}
    views={r['trace_id']:r['path_request'] for r in read_jsonl(FEATURES/'train_public_views.jsonl') if r['trace_id'] in indices}
    orders=sorted(permutations(ARMS),key=lambda p:digest([cfg['order_seed'],p]))
    design=[]
    calls=[]
    cases=sorted(cfg['cases'],key=lambda c:digest([cfg['order_seed'],c['id']]))
    for i,c in enumerate(cases):
        tid=c['id']
        group,source=indices[tid]
        req=views[tid]
        if tid not in protocol['splits']['train'] or body_hash(req)!=source:
            raise ValueError('unverified training source')
        state=req['state']
        pool=list(req['questions']['decisive_step']['criteria'])
        if c['a']==c['b'] or not {c['a'],c['b']}<=set(pool):
            raise ValueError('ineligible contrast')
        bounds=body_ranges(state)[c['a']]
        ks,cs=(locate(state,bounds,c[k]) for k in ('key','control'))
        n=len(enc.ids(c['key']))
        if n!=len(enc.ids(c['control'])) or min(ks[1],cs[1])>max(ks[0],cs[0]):
            raise ValueError('unequal or overlapping step-local spans: '+tid)
        variants=dict(original=req,key_deleted={**req,'state':omit(state,ks)},control_deleted={**req,'state':omit(state,cs)})
        counts={a:enc.count_request(v) for a,v in variants.items()}
        if not 0<counts['key_deleted']==counts['control_deleted']<counts['original']<=cfg['budget']:
            raise ValueError('unequal net deletion or budget mismatch: '+tid)
        order=orders[i%len(orders)]
        for arm in order:
            v=variants[arm]
            calls.append(dict(trace_id=tid+'__'+arm,request=v,request_sha256=body_hash(v),input_tokens=counts[arm]))
        design.append(dict(**c,trace_id=tid,group_id=group,candidates=pool,source_sha256=source,
                           key_span=ks,control_span=cs,control_step=c['a'],span_tokens=n,input_tokens=counts,order=order))
    if len({r['group_id'] for r in design})!=len(design):
        raise ValueError('duplicate group')
    plan=dict(split='train',tag=cfg['tag'],budget=cfg['budget'],p3_protocol_hash=digest(protocol),
              checkpoint=read_json(OUT/'selection.json')['checkpoints'][cfg['tag']],cases=calls,
              source={s:sha256_file(ROOT/'scripts'/s) for s in ('p5_fixed_requests_wholehost.py','paper_mount_run.py')})
    old=audit_old()
    DEST.mkdir(parents=True,exist_ok=False)
    write_json(DEST/'public_plan.json',plan)
    write_jsonl(DEST/'design.jsonl',design)
    write_json(DEST/'pilot_reanalysis.json',old)
    write_json(DEST/'freeze.json',dict(plan=sha256_file(DEST/'public_plan.json'),design=sha256_file(DEST/'design.jsonl'),
               script=sha256_file(__file__),config=sha256_file(CONFIG),key_sha256=blind['key_sha256'],
               features_sha256=sha256_file(FEATURES/'train_features.jsonl'),views_sha256=blind['views_sha256'],
               prior_pilot=old['pilot_sha256'],eligible_groups=len({g for g,h in indices.values()}),
               excluded_groups=len(excluded),n=len(design),prior_group_overlap=0,blind_group_overlap=0,
               human_returns_read=False,private_labels_read=False))


def score():
    seal=read_json(DEST/'freeze.json')
    for path,key in [(DEST/'public_plan.json','plan'),(DEST/'design.jsonl','design'),(CONFIG,'config'),(__file__,'script')]:
        if sha256_file(path)!=seal[key]:
            raise ValueError('freeze mismatch')
    plan=read_json(DEST/'public_plan.json')
    run=DEST/'run'
    status=read_json(run/'status.json')
    if (status['status']!='completed_model_calls' or status['plan_sha256']!=seal['plan'] or status['own_live_children']
        or read_json(run/'gpu_after.json')['own_live_children'] or status['prediction_sha256']!=sha256_file(run/'predictions.jsonl')):
        raise ValueError('unsealed run or outstanding processes')
    index={}
    for call,result in zip(plan['cases'],read_jsonl(run/'predictions.jsonl'),strict=True):
        resp=result['response']; ident=resp['provenance']['checkpoint_identity']
        if result['trace_id']!=call['trace_id'] or resp['usage']['input_tokens']!=call['input_tokens'] or body_hash(call['request'])!=call['request_sha256']:
            raise ValueError('runtime request mismatch')
        if any(ident[k]!=v for k,v in dict(**plan['checkpoint'],tag=plan['tag'],protocol_hash=plan['p3_protocol_hash']).items()):
            raise ValueError('checkpoint mismatch')
        ans=resp['answers']['decisive_step']; probs=ans['probabilities']
        if (set(probs)!=set(call['request']['questions']['decisive_step']['criteria']) or ans['choice'] not in probs or
                not all(0<=p<=1 for p in probs.values()) or abs(sum(probs.values())-1)>.002):
            raise ValueError('invalid native answer')
        index[result['trace_id']]=dict(choice=ans['choice'],probabilities=probs,latency_ms=result['latency_ms'],
                                     input_tokens=call['input_tokens'],measurement=resp['measurement'])
    records=[]
    for r in read_jsonl(DEST/'design.jsonl'):
        answers={}
        for arm in ARMS:
            a=index[r['trace_id']+'__'+arm]; p=a['probabilities']; pa,pb=p[r['a']],p[r['b']]
            answers[arm]=dict(**a,pa=pa,pb=pb,margin=round(pa-pb,8),pair_mass=round(pa+pb,8))
        o,k,c=(answers[s] for s in ARMS)
        records.append(dict(**r,responses=answers,key_flip=k['choice']!=o['choice'],control_flip=c['choice']!=o['choice'],
                            difference=round(c['margin']-k['margin'],8)))
    write_jsonl(DEST/'case_results.jsonl',records)
    summary=describe(records,read_json(CONFIG)['material_margin_change'])
    summary.update(per_arm={arm:{k:mean(r['responses'][arm][k] for r in records) for k in ('pa','pb','margin','latency_ms')} for arm in ARMS},
                   original_top1_a=sum(r['responses']['original']['choice']==r['a'] for r in records),
                   case_results_sha256=sha256_file(DEST/'case_results.jsonl'),predictions_sha256=status['prediction_sha256'])
    write_json(DEST/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','score'))
    {'freeze':freeze,'score':score}[parser.parse_args().stage]()
