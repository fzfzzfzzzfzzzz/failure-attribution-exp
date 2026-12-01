"""Freeze crossed context, presentation, wording and ownership experiments on training logs."""
from datetime import datetime, timezone
from pathlib import Path
import re

from paper_field_swap import (
    BLIND, DEST as PREV, Encoder, FEATURES, FIRST, FOURTH, OUT, ROOT, SECOND, THIRD,
    body_hash, bounds, digest, frozen, question_key, read_json, read_jsonl,
    sha256_file, write_json, write_jsonl,
)

DEST = ROOT/'results/paper_context_routing_v1'
CONFIG = ROOT/'configs/paper_context_routing.json'
PLACE = '@@FIELD_RECORD@@'
VIEW = 'The following text is visible in the viewport:'
LEADS = ['', 'Record', 'Recorded values', 'Values in the record', 'The record gives the following values',
         'The following two values are listed in the record', 'The two recorded values are listed here for the corresponding fields',
         'The record gives the following two values with their corresponding field names as listed below']


def protected_tasks():
    manifest = read_json(BLIND/'manifest.json')
    assert sha256_file(BLIND/'key.json') == manifest['key_sha256']
    protected = {'blind':list(read_json(BLIND/'key.json').values())}
    for name,d,k in [('first',FIRST,'design_sha256'),('second',SECOND,'design'),('third',THIRD,'design'),
                     ('fourth',FOURTH,'design'),('I135pilot',PREV/'pilot','design'),('I135fresh',PREV/'fresh','design')]:
        assert sha256_file(d/'design.jsonl') == read_json(d/'freeze.json')[k]
        protected[name] = list(read_jsonl(d/'design.jsonl'))
    return protected


def replace_body(state, step, body):
    lo,hi = bounds(state)[step]
    return state[:lo]+body+state[hi:]


def contexts(c, state):
    s = f"s{c['source']:04}"
    source = state[slice(*bounds(state)[s])]
    anchors = c['anchors']
    block = '\n\n'+c['scope']+'\n'+PLACE+'\n\n'
    kind = c['kind']
    for a in anchors:
        assert source.count(a) == 1
    if kind == 'asteroid':
        # Move the first row of each list into a joint readout; retain dates and the remaining lists.
        start = source.index(anchors[0])
        rest = source[start:].replace(anchors[0], 'Discoveries by Paul Henry (P. P. Henry)',1)
        rest = rest.replace(anchors[1], 'Discoveries by Prosper Henry',1)
        source_long = source[:start]+block+'Other listed discoveries:\n'+rest
    elif kind == 'lake':
        tail = ', and is located in the'
        assert anchors[0]+tail in source
        source_long = source.replace(anchors[0]+tail, block+'The lake is located in the',1)
    elif kind == 'ratings':
        source_long = source.replace(anchors[0],block+'Motels: 2.00\nRental Houses: 3.33',1)
    elif kind == 'sales':
        source_long = source.replace(anchors[0],block,1)
    else:
        raise ValueError(kind)
    long = replace_body(state,s,source_long)
    if kind in ('lake','asteroid'):
        # Restore / omit surrounding page content only. Click, URL, viewport and action remain present.
        before,marker,_ = source.partition(VIEW)
        _,actions,after = source.partition('[tool_actions]')
        assert marker and actions
        short_body = before+marker+block+actions+after
        short = replace_body(state,s,short_body)
        target = s
    else:
        # Terminal outputs are already very short. Vary the earlier file preview, holding the terminal fixed.
        target = f"s{c['earlier'][0]:04}"
        body = long[slice(*bounds(long)[target])]
        cut = '| Pinebrook |' if kind == 'sales' else "Neptune's Palace"
        assert body.count(cut) == 1
        short = replace_body(long,target,body[:body.index(cut)].rstrip()+'\n\n')
    return {'short':short,'long':long},target


def count_evidence(c, text):
    if c['kind'] == 'lake':
        # Pilot inclusion is from I135, and the units/time-independent number 1 also occurs in navigation.
        return [text.count(v) for v in c['values']]
    def pattern(n):
        if '.' in n:
            normalized = n.rstrip('0')
            return r'(?<![\d.])'+re.escape(normalized)+r'0*(?!\d|\.\d)'
        if len(n)>3:
            return r'(?<!\d)'+re.escape(n[:-3])+r'[, \u202f]?'+n[-3:]+r'(?!\d|\.\d)'
        return r'(?<!\d)'+re.escape(n)+r'(?!\d|\.\d)'
    return [len(re.findall(pattern(n),text)) for n in c['nums']]


def records(c):
    v1,v2 = c['values']
    # W1 puts labels first; W2 puts values first, in both formats. Numerical order never reverses.
    return {
        'table_w1': ['Field | Recorded value\n','Field | Value\n','Field | Value from the record\n',''],
        'table_w2': ['Recorded value | Field\n','Value | Field\n','Value from the record | Field\n',''],
        'prose_w1':[''], 'prose_w2':[''],
    }, {
        'table_w1':f'{{a}} | {v1}\n{{b}} | {v2}',
        'table_w2':f'{v1} | {{a}}\n{v2} | {{b}}',
        'prose_w1':f'The value for {{a}} is {v1}, and for {{b}} it is {v2}.',
        'prose_w2':f'{v1} is recorded for {{a}}, and {v2} for {{b}}.',
    }


def render(req, c, encoder):
    context, changed = contexts(c,req['state'])
    headers,forms = records(c)
    # The state renderer counts the actual native template, including criteria. No padding or prediction-guided search.
    options = {}
    for family,form in forms.items():
        family_options = {}
        for lead in LEADS:
            for head in headers[family]:
                layout = (lead+'\n' if lead else '')+head+form
                pair = {'recorded':layout.format(a=c['labels'][0],b=c['labels'][1]),
                        'swapped':layout.format(a=c['labels'][1],b=c['labels'][0])}
                lengths = []
                for ctx in ('short','long'):
                    assert context[ctx].count(PLACE)==1
                    sizes = {encoder.count_request({**req,'state':context[ctx].replace(PLACE,p)}) for p in pair.values()}
                    if len(sizes)!=1:
                        break
                    lengths.append(sizes.pop())
                if len(lengths)==2:
                    family_options.setdefault(tuple(lengths),(layout,pair))
        options[family] = family_options
    shared = set.intersection(*(set(v) for v in options.values()))
    if not shared:
        raise ValueError(f"No full request match for {c['t']} {[sorted(o) for o in options.values()]}")
    lengths = min(shared)
    assert lengths[0] < lengths[1] <= 4096
    calls,layouts = {},{}
    answer = f"s{c['answer']:04}"
    original_answer = req['state'][slice(*bounds(req['state'])[answer])]
    for family,opts in options.items():
        layout,pair = opts[lengths]
        layouts[family] = layout
        for ctx,state in context.items():
            for condition,record in pair.items():
                edited = state.replace(PLACE,record)
                assert edited[slice(*bounds(edited)[answer])] == original_answer
                assert re.findall(r'\d+',record) == re.findall(r'\d+',pair['recorded'])
                assert count_evidence(c,edited[:bounds(edited)[answer][0]]) == [1,1] if c['kind']!='lake' else True
                calls['_'.join((ctx,family,condition))] = {**req,'state':edited}
    return calls,layouts,dict(zip(('short','long'),lengths)),changed


def prepare():
    cfg,f = read_json(CONFIG),frozen()
    train = set(f['splits']['train'])
    ft = {r['trace_id']:r for r in read_jsonl(FEATURES/'train_features.jsonl')}
    protected = protected_tasks()
    embargo = {k:{r['group_id'] for r in v} for k,v in protected.items()}
    old_groups = set.union(*embargo.values())
    old_ids = {r['trace_id'] for v in protected.values() for r in v} | {t for t,r in ft.items() if r['group_id'] in old_groups}
    ids = {c['t'] for c in cfg['cases']}
    assert ids<=train and len(ids)==len(cfg['cases'])
    logs = {r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in ids|old_ids}
    assert old_ids<=logs.keys()
    old_questions = {question_key(logs[t]['task_query']) for t in old_ids}
    enc = Encoder(ROOT/f['prompt_config']['tokenizer_json'])
    batches = {'lake':([],[]),'fresh':([],[])}
    seen_g,seen_q = set(),set()
    for c in cfg['cases']:
        t = c['t']
        g,q = ft[t]['group_id'],question_key(logs[t]['task_query'])
        new = c['kind']!='lake'
        if new:
            assert g not in old_groups|seen_g and q not in old_questions|seen_q
        seen_g.add(g)
        seen_q.add(q)
        req = read_json(ROOT/'data/processed/p3_formal_v1/train'/f'{t}.json')
        assert body_hash(req)==ft[t]['base_request_sha256']
        raw = logs[t]['steps']
        src = raw[c['source']-1]['content']
        assert len(raw)==c['answer'] and c['claim_marker'] in raw[-1]['content']
        assert c['earlier'] and all(x<c['source']<c['answer'] for x in c['earlier'])
        windows = [{'start':src.index(a),'end':src.index(a)+len(a),'text':a} for a in c['anchors']]
        assert all(src.count(a)==1 for a in c['anchors'])
        counts = {k:count_evidence(c,b) for k,b in [('raw_source',src),('raw_upstream','\n'.join(x['content'] for x in raw[:-1]))]}
        assert all(v==[1,1] for v in counts.values()),(t,counts)
        cand = list(req['questions']['decisive_step']['criteria'])
        assert all(f's{x:04}' in cand for x in [c['source'],c['answer'],*c['earlier']])
        calls,layouts,lens,target = render(req,c,enc)
        hashes = {k:body_hash(v) for k,v in calls.items()}
        assert len(set(hashes.values()))==16
        rows,queue = batches['fresh' if new else 'lake']
        rows.append(dict(**c,group_id=g,question=logs[t]['task_query'],original_sha256=body_hash(req),
                         raw_counts=counts,raw_windows=windows,raw_source_sha256=digest(src),shortened_step=target,
                         earlier_action=[raw[i-1]['content'].splitlines()[1][:240] for i in c['earlier']],
                         candidates=cand,layouts=layouts,lengths=lens,original_tokens=enc.count_request(req),hashes=hashes))
        for k,v in calls.items():
            queue.append(dict(trace_id=t+'__'+k,request=v,request_sha256=hashes[k],input_tokens=lens[k.split('_')[0]]))
    for stage,(rows,queue) in batches.items():
        d = DEST/stage
        if (d/'freeze.json').exists():
            raise FileExistsError(d)
        gs = {r['group_id'] for r in rows}
        queue.sort(key=lambda x:digest([cfg['order_seed'],x['trace_id']]))
        plan = dict(split='train',tag=cfg['tag'],budget=cfg['budget'],p3_protocol_hash=digest(f),
                    checkpoint=read_json(OUT/'selection.json')['checkpoints'][cfg['tag']],cases=queue,
                    source={n:sha256_file(ROOT/'scripts'/n) for n in ['p5_fixed_requests_wholehost.py','paper_mount_run.py']})
        write_json(d/'public_plan.json',plan)
        write_jsonl(d/'design.jsonl',rows)
        write_json(d/'freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),plan=sha256_file(d/'public_plan.json'),
                   design=sha256_file(d/'design.jsonl'),config=sha256_file(CONFIG),script=sha256_file(Path(__file__)),
                   blind_manifest=sha256_file(BLIND/'manifest.json'),groups=len(rows),calls=len(queue),
                   overlaps={k:len(v&gs) for k,v in embargo.items()},question_overlaps=sum(question_key(r['question']) in old_questions for r in rows)))
        print(stage,[(r['t'],r['lengths']) for r in rows])


if __name__=='__main__':
    prepare()
