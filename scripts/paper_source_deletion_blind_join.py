"""Join an already sealed pilot to both independently completed 36-case returns."""
import re
from collections import Counter

from paper_blind_audit import SLOTS, checked
from paper_source_deletion import BLIND, TARGET, body_ranges
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json


def quote_coverage(state, response, edit):
    start,end=body_ranges(state)[edit['step']]
    left,right=edit['span']
    while left<right and state[left].isspace():
        left+=1
    while right>left and state[right-1].isspace():
        right-=1
    coverage={}
    for field in ('source','target','effect','root'):
        step=response.get(field+'Step')
        quote=response.get(field+'Quote','').strip()
        if step!=edit['step'] or not quote:
            continue
        matches=list(re.finditer(re.escape(quote),state[start:end]))
        if len(matches)!=1:
            coverage[field]='ambiguous repeated quotation' if matches else 'unlocated'
            continue
        lo,hi=start+matches[0].start(),start+matches[0].end()
        coverage[field]='covers deleted words' if lo<=left and hi>=right else 'partial overlap' if lo<right and left<hi else 'disjoint'
    return coverage


def main():
    paths=[BLIND/f'sealed_{s}.json' for s in SLOTS]
    if not all(p.is_file() for p in paths):
        raise SystemExit('Awaiting both sealed 36-case human returns.')
    freeze=read_json(TARGET/'freeze.json')
    summary=read_json(TARGET/'summary.json')
    for path,expected in [(BLIND/'manifest.json',freeze['blind_manifest_sha256']),(BLIND/'key.json',freeze['roster_sha256']),
                          (TARGET/'public_plan.json',freeze['public_plan_sha256']),(TARGET/'case_results.jsonl',summary['case_results_sha256'])]:
        if sha256_file(path)!=expected:
            raise ValueError('frozen input or model results changed')
    sealed=[read_json(p) for p in paths]
    if any(digest(r['result'])!=r['digest'] for r in sealed):
        raise ValueError('rater seal changed')
    if len({r['result']['rater'].strip().casefold() for r in sealed})!=2:
        raise ValueError('two distinct human raters required')
    raters=[checked(slot,r['result']) for slot,r in zip(SLOTS,sealed,strict=True)]
    registry=read_json(BLIND/'key.json')
    states={c['trace_id'].removesuffix('__original'):c['request']['state'] for c in read_json(TARGET/'public_plan.json')['cases']
            if c['trace_id'].endswith('__original')}
    joined=[]
    for row in read_jsonl(TARGET/'case_results.jsonl'):
        alias,tid=row['alias'],row['trace_id']
        if registry[alias]['trace_id']!=tid:
            raise ValueError('case identity differs')
        judgments={}
        for slot,answers in zip(SLOTS,raters,strict=True):
            human=answers[alias]
            root=human['root']
            category='A' if root==row['a'] else 'B' if root==row['b'] else 'insufficient' if root=='insufficient' else 'other step'
            judgments[slot]=dict(root=root,pair_category=category,field=human['field'],operation=human['operation'],
                consequence=human['consequence'], key_quote_overlap=quote_coverage(states[tid],human,row['key']),
                control_quote_overlap=quote_coverage(states[tid],human,row['control']))
        a,b=(judgments[s] for s in SLOTS)
        category=a['pair_category'] if a['root']==b['root'] else 'disagreement'
        joined.append(dict(alias=alias,trace_id=tid,model_contrast=row['difference'],original_choice=row['responses']['original']['choice'],
                           a=row['a'],b=row['b'],human_root_agreement=category,raters=judgments))
    dest=TARGET/'coordinator_join'
    dest.mkdir(exist_ok=False)
    write_json(dest/'comparison.json',dict(rater_digests=[r['digest'] for r in sealed], pilot_sha256=summary['case_results_sha256'],
        both_packets_n=[len(r) for r in raters],matched_n=len(joined),agreement_counts=dict(Counter(r['human_root_agreement'] for r in joined)),cases=joined))


if __name__=='__main__':
    main()
