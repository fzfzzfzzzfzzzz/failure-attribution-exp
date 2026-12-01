"""Score native full-pool probabilities against the predeclared receiving branches."""
from itertools import combinations
from statistics import mean, median

from paper_branch_transfer import BLIND, CONFIG, DEST, ROOT, body_hash, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from p5_edge_pilot import verify_response


def predictions(seal, directory=DEST):
    run = directory/'run'
    plan = read_json(directory/'public_plan.json')
    status = read_json(run/'status.json')
    if (status['status']!='completed_model_calls' or status['own_live_children'] or read_json(run/'gpu_after.json')['own_live_children']
            or status['plan_sha256']!=seal['plan'] or status['split']!='train'
            or status['prediction_sha256']!=sha256_file(run/'predictions.jsonl')):
        raise ValueError('Incomplete model run')
    by_id = {}
    for c,r in zip(plan['cases'],read_jsonl(run/'predictions.jsonl'),strict=True):
        t = r['trace_id']
        resp = r['response']
        verify_response(resp,plan,'p3')
        ans = resp['answers']['decisive_step']
        p = ans['probabilities']
        if (c['trace_id']!=t or t in by_id or body_hash(c['request'])!=c['request_sha256'] or
                c['input_tokens']!=resp['usage']['input_tokens'] or c['input_tokens']>plan['budget'] or
                set(c['request']['questions']['decisive_step']['criteria'])!=set(p) or
                not all(0<=v<=1 for v in p.values()) or abs(sum(p.values())-1)>.002 or p[ans['choice']]!=max(p.values())):
            raise ValueError('Invalid native response or request: '+t)
        by_id[t]=dict(probabilities=p,choice=ans['choice'],input_tokens=c['input_tokens'],latency_ms=r['latency_ms'],
                      measurement=resp['measurement'])
    if len(by_id)!=seal['calls']:
        raise ValueError('Call count differs')
    return by_id


def diff(p,s):
    result = {k:round(s[k]-p[k],8) for k in ('receiver','donor','residual')}
    result['tv']=round(sum(abs(v-p['probabilities'][k]) for k,v in s['probabilities'].items())/2,8)
    return result


def score_case(design, obs):
    t=design['trace_id']
    responses={}
    for key in design['hashes']:
        v=obs[t+'__'+key]
        masses={branch:round(sum(v['probabilities'][step] for step in design[branch]),8)
                for branch in ('donor','receiver','residual')}
        responses[key]=dict(**v,**masses,receiver_wins=v['choice'] in design['receiver'])
    p=[responses[f'paraphrase{i}'] for i in range(1,5)]
    s=[responses[f'source{i}'] for i in range(1,5)]
    paired=[diff(x,y) for x,y in zip(p,s,strict=True)]
    within=[dict(pair=[i+1,j+1],**diff(p[i],p[j])) for i,j in combinations(range(4),2)]
    shift=mean(x['receiver'] for x in paired)
    wording=mean(abs(x['receiver']) for x in within)
    wrange=max(abs(x['receiver']) for x in within)
    separation=round(min(x['receiver'] for x in s)-max(x['receiver'] for x in p),8)
    summary=dict(mean_shift=shift,mean_wording=wording,excess=shift-wording,max_wording=wrange,
                 separation=separation,strict_replication=separation>0 and all(x['receiver']>0 for x in paired),
                 positive=sum(x['receiver']>0 for x in paired),above_wording_max=sum(x['receiver']>wrange for x in paired),
                 both_directions=sum(x['receiver']>0 and x['donor']<0 for x in paired),
                 mean_donor_shift=mean(x['donor'] for x in paired),mean_residual_shift=mean(x['residual'] for x in paired),
                 p_wins=sum(x['receiver_wins'] for x in p),s_wins=sum(x['receiver_wins'] for x in s),
                 paired_tv=mean(x['tv'] for x in paired),wording_tv=mean(x['tv'] for x in within))
    sensitivity={}
    if t=='gaia_magentic-one_0155':
        shifts=[round(y['probabilities']['s0003']-x['probabilities']['s0003'],8) for x,y in zip(p,s,strict=True)]
        sensitivity={'date_request_only':dict(receiver=['s0003'],matched=shifts,mean_shift=mean(shifts),
                     separation=min(x['probabilities']['s0003'] for x in s)-max(x['probabilities']['s0003'] for x in p))}
    return dict(trace_id=t,group_id=design['group_id'],donor=design['donor'],receiver=design['receiver'],residual=design['residual'],
                candidates=design['candidates'],kind=design['kind'],responses=responses,paired=paired,within=within,
                summary=summary,sensitivity=sensitivity)


def summarize(rows):
    stats=[r['summary'] for r in rows]
    out={k:mean(x[k] for x in stats) for k in ('mean_shift','mean_wording','excess','paired_tv','wording_tv','mean_donor_shift')}
    out.update({k:sum(x[k] for x in stats) for k in ('positive','above_wording_max','both_directions','p_wins','s_wins','strict_replication')})
    return dict(groups=len(rows),pairs=4*len(rows),positive_groups=sum(s['mean_shift']>0 for s in stats),
                above_wording_groups=sum(s['excess']>0 for s in stats),median_shift=median(s['mean_shift'] for s in stats),**out)


def main():
    seal=read_json(DEST/'freeze.json')
    for path,key in [(DEST/'public_plan.json','plan'),(DEST/'design.jsonl','design'),(CONFIG,'config'),
                     (ROOT/'scripts/paper_branch_transfer.py','script'),(BLIND/'manifest.json','blind_manifest')]:
        if sha256_file(path)!=seal[key]:
            raise ValueError('Frozen artifact changed')
    obs=predictions(seal)
    rows=[score_case(r,obs) for r in read_jsonl(DEST/'design.jsonl')]
    write_jsonl(DEST/'case_results.jsonl',rows)
    summary=dict(all=summarize(rows),knowledge_or_mixed=summarize([r for r in rows if r['kind'] in ('memory','mixed')]),
                 other=summarize([r for r in rows if r['kind'] not in ('memory','mixed')]),
                 mean_latency_ms=mean(x['latency_ms'] for x in obs.values()),
                 peak_allocated_mib=max(x['measurement']['peak_vram_mb'] for x in obs.values()),
                 predictions_sha256=sha256_file(DEST/'run/predictions.jsonl'),results_sha256=sha256_file(DEST/'case_results.jsonl'))
    # Descriptive magnitude check added after inspection; the prespecified endpoint is signed.
    summary['posthoc_magnitude'] = dict(
        mean_abs_receiver_shift=mean(mean(abs(v['receiver']) for v in r['paired']) for r in rows),
        positive_above_max=sum(v['receiver']>r['summary']['max_wording'] for r in rows for v in r['paired']),
        negative_below_minus_max=sum(v['receiver'] < -r['summary']['max_wording'] for r in rows for v in r['paired']))
    write_json(DEST/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    main()
