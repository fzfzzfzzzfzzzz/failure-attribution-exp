"""Verify native evidence-permutation predictions and score the frozen sign per task."""
import argparse
from pathlib import Path
from statistics import mean, median

from paper_field_swap import BLIND, CONFIG, DEST, ROOT, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from score_paper_branch_transfer import predictions


def difference(x,y):
    return round(x-y, 6)


def rank(p, step):
    return 1+sum(v > p[step] for v in p.values())


def score(stage):
    directory = DEST/stage
    seal = read_json(directory/'freeze.json')
    if stage == 'intact':
        assert sha256_file(ROOT/'scripts/paper_field_swap_intact.py') == seal['intact_script']
        assert sha256_file(DEST/'fresh/case_results.jsonl') == seal['parent_fresh_results']
    for path, key in [(directory/'public_plan.json','plan'),(directory/'design.jsonl','design'),
                      (CONFIG,'config'),(ROOT/'scripts/paper_field_swap.py','script'),(BLIND/'manifest.json','blind_manifest')]:
        if sha256_file(path) != seal[key]:
            raise ValueError(f'{path} changed since freeze')
    obs = predictions(seal,directory)
    plan = read_json(directory/'public_plan.json')
    by_id = {x['trace_id']:x for x in plan['cases']}
    rows = []
    for r in read_jsonl(directory/'design.jsonl'):
        t = r['trace_id']
        answer, source = (f's{n:04}' for n in [r['claim_step'],r['source_step']])
        arms = {}
        for k, expected_hash in r['hashes'].items():
            ident = t+'__'+k
            p = obs[ident]
            assert by_id[ident]['request_sha256'] == expected_hash and p['input_tokens'] == r['tokens']
            assert list(by_id[ident]['request']['questions']['decisive_step']['criteria']) == r['candidates']
            arms[k] = dict(**p,answer_rank=rank(p['probabilities'],answer))
        pairs = []
        for wording in ('w1','w2'):
            a,b = (arms[wording+'_'+k] for k in ('recorded','swapped'))
            conflict,support = (a,b) if r['original']=='contradicts' else (b,a)
            pc,ps = (x['probabilities'] for x in (conflict,support))
            delta = {k:difference(pc[k],ps[k]) for k in r['candidates']}
            pairs.append(dict(wording=wording,delta=delta,H=delta[answer],source_delta=delta[source],
                              margin_change=difference(delta[answer],delta[source]),
                              total_variation=round(sum(map(abs,delta.values()))/2,6),
                              choice_changed=a['choice']!=b['choice'],rank_conflict=conflict['answer_rank'],
                              rank_support=support['answer_rank']))
        shifts = [v['H'] for v in pairs]
        wording_gaps = [abs(difference(arms['w1_'+k]['probabilities'][answer], arms['w2_'+k]['probabilities'][answer]))
                        for k in ('recorded','swapped')]
        sep = min(arms[k]['probabilities'][answer] for k in arms if k.endswith(
            'recorded' if r['original']=='contradicts' else 'swapped')) - max(
            arms[k]['probabilities'][answer] for k in arms if k.endswith(
            'swapped' if r['original']=='contradicts' else 'recorded'))
        rows.append(dict(trace_id=t,stratum=r['stratum'],group_id=r['group_id'],claim=answer,source=source,
                         candidates=r['candidates'],tokens=r['tokens'],arms=arms,pairs=pairs,H_mean=mean(shifts),
                         both_positive=min(shifts)>.0001,both_negative=max(shifts)<-.0001,
                         cross_wording_separation=round(sep,6),max_wording_gap=max(wording_gaps)))
    shifts = [p['H'] for r in rows for p in r['pairs']]
    summary = dict(groups=len(rows),calls=len(obs),mean_H=mean(r['H_mean'] for r in rows),
                   median_H=median(r['H_mean'] for r in rows),both_positive=sum(r['both_positive'] for r in rows),
                   both_negative=sum(r['both_negative'] for r in rows),
                   robust_separation=sum(r['cross_wording_separation']>.0001 for r in rows),
                   positive_pairs=sum(x>.0001 for x in shifts),negative_pairs=sum(x<-.0001 for x in shifts),
                   tied_pairs=sum(abs(x)<=.0001 for x in shifts),
                   top_changes=sum(v['choice_changed'] for r in rows for v in r['pairs']),
                   mean_tv=mean(p['total_variation'] for r in rows for p in r['pairs']),
                   mean_latency_ms=mean(p['latency_ms'] for p in obs.values()),
                   peak_allocated_mib=max(p['measurement']['peak_vram_mb'] for p in obs.values()),
                   checkpoint=plan['checkpoint'],predictions_sha256=sha256_file(directory/'run/predictions.jsonl'))
    write_jsonl(directory/'case_results.jsonl',rows)
    write_json(directory/'summary.json',summary)
    print([(r['trace_id'][-4:], [p['H'] for p in r['pairs']]) for r in rows],summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['pilot','fresh','intact'])
    score(p.parse_args().stage)
