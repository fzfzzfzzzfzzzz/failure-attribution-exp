"""Construct and freeze the source-claim by evidence-visibility training experiment."""
from pathlib import Path
import re

from paper_branch_transfer import (BLIND, FEATURES, FIRST, SECOND, DEST as THIRD, Encoder, ROOT, OUT,
                                  body_ranges, body_hash, digest, frozen, locate, read_json, read_jsonl,
                                  sha256_file, write_json, write_jsonl)
from paper_visibility_audit import DEST

CONFIG=ROOT/'configs/paper_evidence_visibility.json'
MASK='[excerpt omitted]'
ARMS=('ordinary_visible','explicit_visible','ordinary_masked','explicit_masked')


def render(req, raw, case):
    source=f"s{case['source_step']:04}"
    claim=f"s{case['claim_step']:04}"
    state=req['state']
    bounds=body_ranges(state)
    if source>=claim or claim not in req['questions']['decisive_step']['criteria']:
        raise ValueError('Source order or claimant invalid')
    a,b=bounds[source]
    l,h=locate(state,bounds[claim],case['old'])
    raw_body=raw['steps'][case['source_step']-1]['content']
    if case['old'] not in raw['steps'][case['claim_step']-1]['content']:
        raise ValueError('Edited claim is absent from original log')
    navigation=raw_body.split('The viewport',1)[0].removeprefix('[output]\n').strip()
    if len(navigation)>1800 or case['key'] in navigation:
        raise ValueError('Invalid navigation context')
    parts=[]
    for kind,s in [('key',case['key']),('control',case['control'])]+[('context',x) for x in case['headers']]:
        start=raw_body.index(s)
        parts.append(dict(kind=kind,start=start,end=start+len(s),text=s))
    parts.sort(key=lambda x:x['start'])
    if any(left['end']>right['start'] for left,right in zip(parts,parts[1:])):
        raise ValueError('Overlapping raw evidence/control')
    tool_lines=[x for x in state[a:b].splitlines() if x.startswith('Observed tool call:')]
    variants={}
    for i,pair in enumerate(case['pairs'],1):
        for arm in ARMS:
            wording,visibility=arm.split('_')
            hidden='control' if visibility=='visible' else 'key'
            windows=[MASK if p['kind']==hidden else p['text'] for p in parts]
            body='\n'+navigation+'\n\n'+'\n\n'.join(windows+tool_lines)+'\n\n'
            altered=state[:a]+body+state[b:l]+pair[wording]+state[h:]
            # Graph quotations can duplicate excised source text or the old claim wording.
            head,tail=altered.split('\nInferred producer-to-consumer dependencies.',1)
            tail=re.sub(rf'^(?:{source}|{claim}) excerpt: [^\n]*(?:\n|$)','',tail,flags=re.M)
            altered=head+'\nInferred producer-to-consumer dependencies.'+tail
            variants[f'{i}_{arm}']={**req,'state':altered}
            check=body_ranges(altered)
            upstream=altered[:check[claim][0]]+'\n'+tail
            if visibility=='masked' and any(x.casefold() in upstream.casefold() for x in case['markers']):
                raise ValueError('Diagnostic field remains upstream or in graph: '+case['trace_id'])
            if altered.count(MASK)!=1 or (visibility=='visible')!=(case['key'] in altered[slice(*check[source])]):
                raise ValueError('Invalid intervention')
    return variants,parts


def prepare():
    cfg=read_json(CONFIG)
    f=frozen()
    manifest=read_json(BLIND/'manifest.json')
    if sha256_file(BLIND/'key.json')!=manifest['key_sha256'] or sha256_file(FEATURES/'train_public_views.jsonl')!=manifest['views_sha256']:
        raise ValueError('Frozen roster or public views changed')
    groups={'blind':{r['group_id'] for r in read_json(BLIND/'key.json').values()}}
    for label,directory,key in [('first',FIRST,'design_sha256'),('second',SECOND,'design'),('third',THIRD,'design')]:
        if sha256_file(directory/'design.jsonl')!=read_json(directory/'freeze.json')[key]:
            raise ValueError('Prior cohort changed')
        groups[label]={r['group_id'] for r in read_jsonl(directory/'design.jsonl')}
    excluded=set.union(*groups.values())
    idx={r['trace_id']:(r['group_id'],r['path_request_sha256']) for r in read_jsonl(FEATURES/'train_features.jsonl')
         if r['route']=='review' and r['group_id'] not in excluded}
    ids={c['trace_id'] for c in cfg['cases']}
    if len(ids)!=len(cfg['cases']) or not ids <= idx.keys() or not ids <= set(f['splits']['train']):
        raise ValueError('Invalid cohort')
    reqs={r['trace_id']:r['path_request'] for r in read_jsonl(FEATURES/'train_public_views.jsonl') if r['trace_id'] in ids}
    logs={r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in ids}
    enc=Encoder(ROOT/f['prompt_config']['tokenizer_json'])
    rows,calls=[],[]
    for c in cfg['cases']:
        t=c['trace_id'];g,original=idx[t];req=reqs[t]
        if original!=body_hash(req) or len(enc.ids(c['key']))!=len(enc.ids(c['control'])):
            raise ValueError('Original hash or span length mismatch: '+t)
        variants,parts=render(req,logs[t],c)
        counts={k:enc.count_request(v) for k,v in variants.items()}
        hashes={k:body_hash(v) for k,v in variants.items()}
        for i in (1,2):
            if len({counts[f'{i}_{arm}'] for arm in ARMS})!=1:
                raise ValueError('Four cells differ in tokens: '+str(counts))
        if len(set(hashes.values()))!=8 or max(counts.values())>cfg['budget']:
            raise ValueError('Budget or duplicate violation')
        pos=c['source_step']-1
        rows.append(dict(**c,group_id=g,candidates=list(req['questions']['decisive_step']['criteria']),original_sha256=original,
                         original_tokens=enc.count_request(req),source_body_sha256=digest(logs[t]['steps'][pos]['content']),
                         raw_windows=parts,matched_span_tokens=len(enc.ids(c['key'])),counts=counts,hashes=hashes))
        calls.extend(dict(trace_id=t+'__'+k,request=v,request_sha256=hashes[k],input_tokens=counts[k]) for k,v in variants.items())
    selected={r['group_id'] for r in rows}
    if len(selected)!=len(rows) or selected & excluded:
        raise ValueError('Duplicate task group')
    calls.sort(key=lambda c:digest([cfg['order_seed'],c['trace_id']]))
    plan=dict(split='train',tag=cfg['tag'],budget=cfg['budget'],p3_protocol_hash=digest(f),
              checkpoint=read_json(OUT/'selection.json')['checkpoints'][cfg['tag']],cases=calls,
              source={n:sha256_file(ROOT/'scripts'/n) for n in ('p5_fixed_requests_wholehost.py','paper_mount_run.py')})
    if (DEST/'freeze.json').exists():
        raise FileExistsError('Design already frozen')
    audit_hash=sha256_file(DEST/'prior_claim_audit.jsonl')
    write_json(DEST/'public_plan.json',plan)
    write_jsonl(DEST/'design.jsonl',rows)
    write_json(DEST/'freeze.json',dict(plan=sha256_file(DEST/'public_plan.json'),design=sha256_file(DEST/'design.jsonl'),
               config=sha256_file(CONFIG),script=sha256_file(Path(__file__)),audit=audit_hash,blind_manifest=sha256_file(BLIND/'manifest.json'),
               overlaps={k:len(v & selected) for k,v in groups.items()},eligible_groups=len(set(g for g,h in idx.values())),
               groups=len(selected),calls=len(calls),private_labels_read=False,human_returns_read=False))
    print([(r['trace_id'],r['matched_span_tokens'],r['counts']['1_explicit_visible'],r['counts']['2_explicit_visible']) for r in rows])


if __name__=='__main__':
    prepare()
