"""Secondary original-context control following the main five-group experiment."""
from datetime import datetime, timezone
from pathlib import Path
import re

from paper_field_swap import (BLIND, CONFIG, DEST, Encoder, ROOT, body_hash, bounds, digest,
                              frozen, read_json, read_jsonl, sha256_file, write_json, write_jsonl)


def prepare():
    fresh = DEST/'fresh'
    directory = DEST/'intact'
    if (directory/'freeze.json').exists():
        raise FileExistsError(directory)
    seal = read_json(fresh/'freeze.json')
    assert sha256_file(fresh/'design.jsonl') == seal['design']
    screened = {}
    eligible = []
    for row in read_jsonl(fresh/'design.jsonl'):
        t = row['trace_id']
        req = read_json(ROOT/'data/processed/p3_formal_v1/train'/f'{t}.json')
        assert body_hash(req) == row['original_sha256']
        a,b = bounds(req['state'])[f"s{row['source_step']:04}"]
        counts = [len(re.findall(r'(?<!\w)' + re.escape(v) + r'(?!\w)', req['state'][a:b])) for v in row['values']]
        screened[t] = counts
        if counts == [1,1]:
            eligible.append((row,req,a,b))
    assert len(eligible) == 1
    row,req,a,b = eligible[0]
    assert row['trace_id'].endswith('_0266')
    old = 'The lake has a maximum length of 2.5 kilometres (1.6 mi) and a maximum width of 1 kilometre (0.62 mi)'
    forms = [old.replace('length','{a}').replace('width','{b}'),
             'The lake has maximum dimensions of 2.5 kilometres (1.6 mi) in {a} and 1 kilometre (0.62 mi) in {b}']
    assert req['state'][a:b].count(old) == 1
    lo = req['state'].index(old,a,b)
    enc = Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    calls, hashes = [], {}
    for i,form in enumerate(forms,1):
        states = []
        for cond,(lab1,lab2) in [('recorded',('length','width')),('swapped',('width','length'))]:
            state = req['state'][:lo]+form.format(a=lab1,b=lab2)+req['state'][lo+len(old):]
            k = f'w{i}_{cond}'
            v = {**req,'state':state}
            length = enc.count_request(v)
            assert length == row['original_tokens'] <= read_json(CONFIG)['budget']
            assert re.findall(r'\d+',state) == re.findall(r'\d+',req['state'])
            if k == 'w1_recorded':
                assert v == req
            hashes[k] = body_hash(v)
            calls.append(dict(trace_id=row['trace_id']+'__'+k,request=v,request_sha256=hashes[k],input_tokens=length))
            states.append(state)
        # Both words have different character lengths. Their exchange leaves the numeric
        # spans and surrounding text in the same order, with all other words untouched.
        assert re.sub(r'\b(length|width)\b','FIELD',states[0]) == re.sub(r'\b(length|width)\b','FIELD',states[1])
    assert len(set(hashes.values())) == 4
    row = {**row, 'hashes':hashes,'stratum':'intact', 'tokens':row['original_tokens'],
           'templates':forms,'predeclared_direction':'recorded minus swapped probability of s0005 > 0 for both wordings',
           'screening_counts':screened}
    plan = read_json(fresh/'public_plan.json')
    plan['cases'] = sorted(calls,key=lambda x:digest(['intact-field-permutation-v1',x['trace_id']]))
    write_json(directory/'public_plan.json',plan)
    write_jsonl(directory/'design.jsonl',[row])
    write_json(directory/'freeze.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),calls=4,groups=1,
               plan=sha256_file(directory/'public_plan.json'),design=sha256_file(directory/'design.jsonl'),
               config=sha256_file(CONFIG),script=seal['script'],intact_script=sha256_file(Path(__file__)),
               blind_manifest=sha256_file(BLIND/'manifest.json'),parent_fresh_results=sha256_file(fresh/'case_results.jsonl'),
               primary=False,screening='All fresh cases with exactly one occurrence of each complete value in the original source step.'))
    print(screened, row['tokens'])


if __name__=='__main__':
    prepare()
