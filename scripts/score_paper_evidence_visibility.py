"""Verify public training responses and evaluate the prospectively signed interaction."""
from statistics import mean, median

from paper_evidence_visibility import ARMS, BLIND, CONFIG, DEST, ROOT, body_hash, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from p5_edge_pilot import verify_response


def score():
    seal=read_json(DEST/'freeze.json')
    for path,key in [(DEST/'public_plan.json','plan'),(DEST/'design.jsonl','design'),(CONFIG,'config'),
                     (ROOT/'scripts/paper_evidence_visibility.py','script'),(BLIND/'manifest.json','blind_manifest'),
                     (DEST/'prior_claim_audit.jsonl','audit')]:
        if sha256_file(path)!=seal[key]:
            raise ValueError('Freeze mismatch: '+key)
    plan=read_json(DEST/'public_plan.json')
    run=DEST/'run'
    status=read_json(run/'status.json')
    if (status['status']!='completed_model_calls' or status['split']!='train' or status['plan_sha256']!=seal['plan']
            or status['own_live_children'] or read_json(run/'gpu_after.json')['own_live_children']
            or status['prediction_sha256']!=sha256_file(run/'predictions.jsonl')):
        raise ValueError('Unverified run or unreleased model')
    outputs={}
    for c,r in zip(plan['cases'],read_jsonl(run/'predictions.jsonl'),strict=True):
        resp=r['response']
        verify_response(resp,plan,'p3')
        ans=resp['answers']['decisive_step']; p=ans['probabilities']; t=c['trace_id']
        if (r['trace_id']!=t or t in outputs or c['request_sha256']!=body_hash(c['request'])
                or resp['usage']['input_tokens']!=c['input_tokens'] or c['input_tokens']>plan['budget']
                or set(p)!=set(c['request']['questions']['decisive_step']['criteria'])
                or not all(0<=v<=1 for v in p.values()) or abs(sum(p.values())-1)>.002
                or p[ans['choice']]!=max(p.values())):
            raise ValueError('Request, budget or native response mismatch: '+t)
        outputs[t]=dict(choice=ans['choice'],probabilities=p,input_tokens=c['input_tokens'],
                        latency_ms=r['latency_ms'],measurement=resp['measurement'])
    if len(outputs)!=seal['calls']:
        raise ValueError('Missing calls')
    rows=[]
    for design in read_jsonl(DEST/'design.jsonl'):
        t=design['trace_id']; step=f"s{design['claim_step']:04}"
        direction=-1 if design['relationship']=='supported' else 1
        pairs=[]
        for i in (1,2):
            cells={k:outputs[t+'__'+str(i)+'_'+k] for k in ARMS}
            effects={}
            for candidate in design['candidates']:
                p={k:v['probabilities'][candidate] for k,v in cells.items()}
                visible=round(p['explicit_visible']-p['ordinary_visible'],8)
                masked=round(p['explicit_masked']-p['ordinary_masked'],8)
                effects[candidate]=dict(visible=visible,masked=masked,interaction=round(visible-masked,8))
            pairs.append(dict(pair=i,cells=cells,effects=effects,target=effects[step],
                              aligned=direction*effects[step]['interaction']))
        result={k:mean(p['target'][k] for p in pairs) for k in ('visible','masked','interaction')}
        result.update(aligned=direction*result['interaction'],both_in_expected_direction=all(p['aligned']>0 for p in pairs))
        rows.append(dict(trace_id=t,group_id=design['group_id'],claimant=step,candidates=design['candidates'],
                         relationship=design['relationship'],stratum=design['stratum'],pairs=pairs,summary=result))
    write_jsonl(DEST/'case_results.jsonl',rows)
    def summary(group):
        return dict(groups=len(group),mean_interaction=mean(r['summary']['interaction'] for r in group),
                    mean_aligned=mean(r['summary']['aligned'] for r in group),median_aligned=median(r['summary']['aligned'] for r in group),
                    aligned_groups=sum(r['summary']['aligned']>0 for r in group),
                    both_wordings_aligned=sum(r['summary']['both_in_expected_direction'] for r in group),
                    aligned_pairs=sum(p['aligned']>0 for r in group for p in r['pairs']))
    main=[r for r in rows if r['stratum']=='primary']
    out=dict(primary=summary(main),supported=summary([r for r in main if r['relationship']=='supported']),
             contradicted=summary([r for r in main if r['relationship']=='contradicted']),
             partial=summary([r for r in rows if r['stratum']=='partial']),calls=len(outputs),
             mean_latency_ms=mean(v['latency_ms'] for v in outputs.values()),
             peak_allocated_mib=max(v['measurement']['peak_vram_mb'] for v in outputs.values()),
             prediction_sha256=status['prediction_sha256'],case_results_sha256=sha256_file(DEST/'case_results.jsonl'))
    # Descriptive follow-up after scoring: the main effect of field visibility at fixed wording.
    changes=[p['cells'][w+'_visible']['probabilities'][r['claimant']]
             -p['cells'][w+'_masked']['probabilities'][r['claimant']]
             for r in main for p in r['pairs'] for w in ('ordinary','explicit')]
    out['posthoc_fixed_wording_visibility']=dict(comparisons=len(changes),negative=sum(x<0 for x in changes),
                                                 mean_visible_minus_masked=mean(changes))
    write_json(DEST/'summary.json',out)
    print(out)


if __name__=='__main__':
    score()
