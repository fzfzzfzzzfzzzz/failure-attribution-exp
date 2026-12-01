"""Audit the public prefixes and freeze a factorial terminal contradiction study."""
import ast
from datetime import datetime, timezone
from pathlib import Path
import re

from paper_context_routing import (BLIND, DEST as PREVIOUS, Encoder, OUT, ROOT, body_hash,
                                   bounds, digest, frozen, read_json, read_jsonl, sha256_file,
                                   write_json, write_jsonl)

CONFIG = ROOT/'configs/paper_terminal_contradiction.json'
DEST = ROOT/'results/paper_terminal_contradiction_v1'
HIDDEN = '[value not shown]'


def audit_source(c, steps):
    s2, s3, s4, s5, s6, s7 = steps[1:]
    code = re.search(r'\x60{3}python\n(.*?)\n\x60{3}',s4,re.S).group(1)
    if c['kind']=='sales':
        fields = {}
        for name in c['labels']:
            row = next(row for row in s2.splitlines() if row.startswith('| '+name+' |'))
            fields[name] = [int(x.strip()) for x in row.strip('|').split('|')[1:]]
        assert all(len(v)==6 for v in fields.values())
        assert "cities.set_index('Location').sum(axis=1)" in code and 'across all menu items' in s3
        totals = {name:sum(v) for name,v in fields.items()}
        assert totals=={'Wharvton':12055,'Algrimand':11907}
        check = dict(source_cells=fields,full_totals=totals,
                     first_discrepancy='s0006',why='s3 requests all menu items; s4 sums the six columns. The recorded Wharvton total omits exactly its first item (1983); this equality does not establish the runtime cause.')
    else:
        assignment = next(n for n in ast.parse(code).body if isinstance(n,ast.Assign)
                          and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='accommodations')
        data = ast.literal_eval(assignment.value)
        names = [s2.index(name) for group in data.values() for name,_ in group]
        ratings = [(int(x),y) for x,y in re.findall(r'(?m)^([0-5]) (Yes|No)$',s2)]
        assert names==sorted(names) and [v for group in data.values() for _,v in group]==[v for v,_ in ratings]
        assert 'sum(ratings) / len(ratings)' in code and 'Vacancy' not in code
        points = iter(ratings)
        totals = {}
        for group,items in data.items():
            pairs = [next(points) for _ in items]
            yes = [n for n,y in pairs if y=='Yes']
            totals[group] = dict(all_n=len(pairs),all_sum=sum(n for n,_ in pairs),
                                 all_mean=sum(n for n,_ in pairs)/len(pairs),
                                 available_n=len(yes),available_sum=sum(yes),available_mean=sum(yes)/len(yes))
        assert [round(v['all_mean'],2) for v in totals.values()]==[3.8,2.2,3.5,3.4]
        assert [round(v['available_mean'],2) for v in totals.values()]==[3.67,2,3,3.5]
        check = dict(recomputed=totals,first_discrepancy='s0006',
                     why='s3 and s4 use every accommodation; s6 changes to vacancy-only, reports Rental Houses 3.33 rather than 3.00 even under that filter, and its original winner disagrees with its own ranking.')
    assert s6.rstrip().endswith('FINAL ANSWER: '+c['original_terminal'])
    assert s7.rstrip().endswith('FINAL ANSWER: '+c['fixed_final'])
    return dict(trace_id=c['t'],s3=s3,s4_code=code,s5=s5,s6=s6,s7=s7,
                raw_step_sha256=[digest(s) for s in steps],**check)


def redact_sales(state,labels):
    start,end = bounds(state)['s0002']
    body = state[start:end]
    for name in labels:
        pattern = r'(?m)^\| '+re.escape(name)+r' \|(?: \d+ \|){6}$'
        body,n = re.subn(pattern,lambda m:re.sub(r'\d+',HIDDEN,m[0]),body)
        assert n==1
    assert body.count(HIDDEN)==12
    return state[:start]+body+state[end:]


def terminal(req,c,view,swapped,winner,wording):
    state = req['state'] if view=='full' else redact_sales(req['state'],c['labels'])
    left,right = bounds(state)['s0006']
    body = state[left:right]
    vals = c['values']
    amounts = vals[::-1] if swapped else vals
    for label,before,after in zip(c['labels'],vals,amounts,strict=True):
        middle = ' total sales: ' if c['kind']=='sales' else ': '
        old,new = label+middle+before,label+middle+after
        assert body.count(old)==1
        body = body.replace(old,new)
    other = next(n for n in c['labels'] if n!=winner)
    old = 'FINAL ANSWER: '+c['original_terminal']+'\n'
    assert body.count(old)==1
    body = body.replace(old,'FINAL ANSWER: '+wording.format(winner=winner,other=other)+'\n')
    return {**req,'state':state[:left]+body+state[right:]}


def freeze():
    if (DEST/'freeze.json').exists():
        raise FileExistsError('Already frozen')
    cfg,protocol = read_json(CONFIG),frozen()
    old = PREVIOUS/'fresh'
    seal = read_json(old/'freeze.json')
    assert sha256_file(old/'design.jsonl')==seal['design'] and seal['overlaps']['blind']==0
    assert seal['blind_manifest']==sha256_file(BLIND/'manifest.json')
    prior = {r['t']:r for r in read_jsonl(old/'design.jsonl')}
    ids = {c['t'] for c in cfg['cases']}
    assert ids=={'gaia_magentic-one_0248','gaia_magentic-one_0265'} and ids<=set(protocol['splits']['train'])
    raw = {r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in ids}
    enc = Encoder(ROOT/protocol['prompt_config']['tokenizer_json'])
    designs,calls,audits = [],[],[]
    for c in cfg['cases']:
        t=c['t']
        req=read_json(ROOT/'data/processed/p3_formal_v1/train'/f'{t}.json')
        assert body_hash(req)==prior[t]['original_sha256']
        labels=c['labels']
        cand=list(req['questions']['decisive_step']['criteria'])
        assert cand==[f's{i:04}' for i in range(1,8)]
        audits.append(audit_source(c,[s['content'] for s in raw[t]['steps']]))
        lengths=set()
        for view in (['full','sales_amounts_unshown'] if c['kind']=='sales' else ['full']):
            for swapped in (False,True):
                amounts = c['values'][::-1] if swapped else c['values']
                numerical = max(zip(labels,map(float,amounts)),key=lambda x:x[1])[0]
                for k,winner in enumerate(labels):
                    local = 's0006' if winner!=numerical else ('s0007' if winner!=c['fixed_final'] else None)
                    target = 's0006' if view=='full' else local
                    for wi,wording in enumerate(cfg['wordings'],1):
                        v=terminal(req,c,view,swapped,winner,wording)
                        change_allowed={'s0006'} if view=='full' else {'s0002','s0006'}
                        assert all(v['state'][slice(*bounds(v['state'])[s])]==req['state'][slice(*bounds(req['state'])[s])]
                                   for s in cand if s not in change_allowed)
                        key=f"{t}__{view}_{int(swapped)}_{k}_w{wi}"
                        n,h=enc.count_request(v),body_hash(v)
                        lengths.add(n)
                        calls.append(dict(trace_id=key,request=v,request_sha256=h,input_tokens=n))
                        designs.append(dict(id=key,trace=t,group=prior[t]['group_id'],kind=c['kind'],view=view,
                                            swapped=swapped,wording=wi,numerical_winner=numerical,terminal_winner=winner,
                                            final=c['fixed_final'],terminal_disagrees_with_numbers=winner!=numerical,
                                            final_disagrees_with_terminal=c['fixed_final']!=winner,local_first=local,
                                            visible_first=target,candidates=cand,tokens=n,request_sha256=h))
        assert len(lengths)==1 and max(lengths)<=cfg['budget']
    assert len(calls)==24 and len({c['request_sha256'] for c in calls})==24
    calls.sort(key=lambda x:digest([cfg['seed'],x['trace_id']]))
    plan=dict(split='train',tag=cfg['tag'],budget=cfg['budget'],p3_protocol_hash=digest(protocol),
              checkpoint=read_json(OUT/'selection.json')['checkpoints'][cfg['tag']],cases=calls,
              source={n:sha256_file(ROOT/'scripts'/n) for n in ['p5_fixed_requests_wholehost.py','paper_mount_run.py']})
    write_jsonl(DEST/'audit.jsonl',audits)
    write_jsonl(DEST/'design.jsonl',designs)
    write_json(DEST/'public_plan.json',plan)
    write_json(DEST/'freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),calls=len(calls),groups=2,
               blind_group_overlap=0,human_returns_read=False,blind_manifest=seal['blind_manifest'],parent=sha256_file(old/'freeze.json'),
               script=sha256_file(Path(__file__)),config=sha256_file(CONFIG),audit=sha256_file(DEST/'audit.jsonl'),
               plan=sha256_file(DEST/'public_plan.json'),design=sha256_file(DEST/'design.jsonl')))
    print([(t,sorted({r['tokens'] for r in designs if r['trace']==t})) for t in sorted(ids)])


if __name__=='__main__':
    freeze()
