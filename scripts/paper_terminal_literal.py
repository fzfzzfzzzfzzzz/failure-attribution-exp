"""Preregister and score the same terminal interventions in the code's actual output format."""
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from paper_terminal_contradiction import (DEST as PARENT, Encoder, ROOT, body_hash, bounds, digest,
                                          frozen, read_json, read_jsonl, sha256_file, write_json, write_jsonl)
from score_paper_branch_transfer import predictions
from score_paper_terminal_contradiction import evaluate, contrast

DEST = PARENT/'literal'


def build():
    if (DEST/'freeze.json').exists():
        raise FileExistsError('Already frozen')
    seal = read_json(PARENT/'freeze.json')
    assert sha256_file(PARENT/'public_plan.json')==seal['plan'] and sha256_file(PARENT/'design.jsonl')==seal['design']
    plan = read_json(PARENT/'public_plan.json')
    design = {r['id']:r for r in read_jsonl(PARENT/'design.jsonl')}
    enc = Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    rows, calls = [], []
    for c in plan['cases']:
        r = design[c['trace_id']]
        if r['wording']!=1:
            continue
        req = c['request']
        i,j = bounds(req['state'])['s0006']
        body,n = re.subn(r'(?m)^FINAL ANSWER: [^\n]*','FINAL ANSWER: '+r['terminal_winner'],req['state'][i:j])
        assert n==1
        state = req['state'][:i]+body+req['state'][j:]
        marker = '\nFailed execution,'
        assert state.count(marker)==1
        for pad in range(20):
            gap = '\n'+'\n \t'*pad
            literal = {**req,'state':state.replace(marker,gap+marker)}
            if enc.count_request(literal)==r['tokens']:
                break
        else:
            raise ValueError('No whitespace match')
        assert literal['state'].replace(gap+marker,marker)==state
        key = r['id'].removesuffix('w1')+'literal'
        h = body_hash(literal)
        rows.append({**r,'id':key,'wording':'literal','parent_id':r['id'],'request_sha256':h,'separator_padding':gap})
        calls.append(dict(trace_id=key,request=literal,request_sha256=h,input_tokens=r['tokens']))
    assert len(rows)==len(calls)==len({c['request_sha256'] for c in calls})==12
    calls.sort(key=lambda c:digest(['terminal-literal-20261119',c['trace_id']]))
    write_jsonl(DEST/'design.jsonl',rows)
    write_json(DEST/'public_plan.json',{**plan,'cases':calls})
    write_json(DEST/'freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),calls=12,parent=sha256_file(PARENT/'freeze.json'),
               design=sha256_file(DEST/'design.jsonl'),plan=sha256_file(DEST/'public_plan.json'),script=sha256_file(Path(__file__)),
               estimand='Identical preregistered semantic targets under the literal print format. Report all ranks/probabilities and both s6 to s7 single factor paths. Padding is exclusively whitespace at the task/log boundary.'))
    print(DEST)


def score():
    from collections import Counter
    from statistics import mean

    seal=read_json(DEST/'freeze.json')
    for p,k in [(PARENT/'freeze.json','parent'),(DEST/'design.jsonl','design'),(DEST/'public_plan.json','plan'),(Path(__file__),'script')]:
        assert sha256_file(p)==seal[k]
    obs=predictions(seal,DEST)
    rows=[]
    for r in read_jsonl(DEST/'design.jsonl'):
        o=obs[r['id']]
        assert set(o['probabilities'])==set(r['candidates']) and o['input_tokens']==r['tokens']
        rows.append(dict(**r,**o,visible_eval=evaluate(o['probabilities'],r['visible_first'],o['choice'])))
    masked=[r for r in rows if r['view']!='full']
    late=next(r for r in masked if r['visible_first']=='s0007')
    moves=[contrast(r,late,'numbers' if r['swapped']!=late['swapped'] else 'verdict') for r in masked if r['visible_first']=='s0006']
    assert len(moves)==2
    views={}
    for group in {r['kind']+'_'+r['view'] for r in rows}:
        gs=[r for r in rows if r['kind']+'_'+r['view']==group]
        valid=[r for r in gs if r['visible_eval']]
        views[group]=dict(n=len(gs),scored=len(valid),hits=sum(r['visible_eval']['top1'] for r in valid),choices=dict(Counter(r['choice'] for r in gs)))
    out=dict(views=views,moves=moves,mean_latency_ms=mean(r['latency_ms'] for r in rows),
             peak_allocated_mib=max(r['measurement']['peak_vram_mb'] for r in rows))
    write_jsonl(DEST/'case_results.jsonl',rows)
    write_json(DEST/'summary.json',out)
    print(out)


if __name__=='__main__':
    {'freeze':build,'score':score}[sys.argv[1]]()
