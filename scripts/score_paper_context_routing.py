"""Compute within-trajectory, signed candidate shifts after verifying every native response."""
import argparse
from statistics import mean

from paper_context_routing import BLIND, CONFIG, DEST, ROOT, body_hash, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from score_paper_branch_transfer import predictions

EPS = .0001
METRICS = ('answer_drop','direct','earlier','other')
def avg(xs):
    return round(mean(xs),8)


def score_case(r,obs):
    direct,answer = (f's{x:04}' for x in (r['source'],r['answer']))
    earlier = [f's{x:04}' for x in r['earlier']]
    other = [k for k in r['candidates'] if k not in {direct,answer,*earlier}]
    arms = {k:obs[r['t']+'__'+k] for k in r['hashes']}
    comparisons = []
    for ctx in ('short','long'):
        for fmt in ('table','prose'):
            for word in ('w1','w2'):
                prefix = '_'.join([ctx,fmt,word])+'_'
                recorded,swapped = [arms[prefix+k] for k in ('recorded','swapped')]
                conflict,support = (recorded,swapped) if r['original']=='conflict' else (swapped,recorded)
                a,b = [x['probabilities'] for x in (conflict,support)]
                change = {k:round(b[k]-a[k],6) for k in r['candidates']}
                drop,dgain,egain,rest = -change[answer],change[direct],round(sum(change[k] for k in earlier),6),round(sum(change[k] for k in other),6)
                rounding_residual = round(dgain+egain+rest-drop,6)
                assert abs(rounding_residual)<=len(change)*.000101
                gap = round(dgain-egain,6)
                outcome = 'direct' if gap>EPS else ('earlier' if gap < -EPS else 'tie')
                positives = [k for k in r['candidates'] if k!=answer and change[k]>EPS]
                largest = [k for k in positives if change[k]==max(change[j] for j in positives)]
                comparisons.append(dict(context=ctx,format=fmt,wording=word,answer_drop=drop,direct=dgain,earlier=egain,other=rest,
                               net_change_by_candidate=change,rounding_residual=rounding_residual,
                               direct_vs_earlier=outcome if drop>EPS else 'no_drop',largest_gains=largest,
                               conflict_top=conflict['choice'],support_top=support['choice'],
                               rank_conflict=1+sum(p>a[answer] for p in a.values()),rank_support=1+sum(p>b[answer] for p in b.values())))
    cells = {ctx+'_'+fmt:{m:avg(p[m] for p in comparisons if p['context']==ctx and p['format']==fmt) for m in METRICS}
             for ctx in ('short','long') for fmt in ('table','prose')}
    contrasts = {}
    for m in METRICS:
        st,sp,lt,lp = [cells[k][m] for k in ('short_table','short_prose','long_table','long_prose')]
        contrasts[m] = dict(long_minus_short_table=round(lt-st,8),long_minus_short_prose=round(lp-sp,8),
                            table_minus_prose_short=round(st-sp,8),table_minus_prose_long=round(lt-lp,8),
                            interaction=round((lt-st)-(lp-sp),8))
    return dict(trace_id=r['t'],group_id=r['group_id'],kind=r['kind'],original=r['original'],retrieval=r['retrieval'],
                claim=answer,direct_step=direct,earlier_steps=earlier,remaining=other,candidates=r['candidates'],lengths=r['lengths'],
                arms=arms,comparisons=comparisons,cells=cells,contrasts=contrasts)


def summarize(rows):
    pairs = [p for r in rows for p in r['comparisons']]
    down = [p for p in pairs if p['answer_drop']>EPS]
    n = lambda pred:sum(bool(pred(p)) for p in pairs)
    recipients = {k:sum(p['direct_vs_earlier']==k for p in down) for k in ('direct','earlier','tie')}
    largest = dict(direct=0,earlier=0,other=0,tied_or_unresolved=0)
    for row in rows:
        for p in row['comparisons']:
            if p['answer_drop']<=EPS:
                continue
            ordered = sorted(((v,k) for k,v in p['net_change_by_candidate'].items() if k!=row['claim']),reverse=True)
            if ordered[0][0]<=EPS or round(ordered[0][0]-ordered[1][0],6)<=EPS:
                role = 'tied_or_unresolved'
            else:
                step = ordered[0][1]
                role = 'direct' if step==row['direct_step'] else ('earlier' if step in row['earlier_steps'] else 'other')
            largest[role]+=1
    return dict(tasks=len(rows),pairs=len(pairs),down=len(down),up=n(lambda p:p['answer_drop'] < -EPS),
                flat=n(lambda p:abs(p['answer_drop'])<=EPS),top_changes=n(lambda p:p['conflict_top']!=p['support_top']),
                recipients_when_answer_drops=recipients,largest_individual_gain_when_answer_drops=largest,
                task_equal_means={m:avg(avg(p[m] for p in r['comparisons']) for r in rows) for m in METRICS},
                means_conditional_on_drop={m:avg(p[m] for p in down) for m in METRICS} if down else None)


def score(stage):
    d = DEST/stage
    seal = read_json(d/'freeze.json')
    for p,k in [(CONFIG,'config'),(ROOT/'scripts/paper_context_routing.py','script'),(d/'public_plan.json','plan'),
                (d/'design.jsonl','design'),(BLIND/'manifest.json','blind_manifest')]:
        assert sha256_file(p)==seal[k]
    if stage=='fresh':
        assert not any(seal['overlaps'].values()) and seal['question_overlaps']==0
    obs = predictions(seal,d)
    plan = {x['trace_id']:x for x in read_json(d/'public_plan.json')['cases']}
    rows = []
    for row in read_jsonl(d/'design.jsonl'):
        for k,v in row['hashes'].items():
            ident = row['t']+'__'+k
            assert v==plan[ident]['request_sha256'] and body_hash(plan[ident]['request'])==v
            assert obs[ident]['input_tokens']==row['lengths'][k.split('_')[0]]
            assert list(plan[ident]['request']['questions']['decisive_step']['criteria'])==row['candidates']
        rows.append(score_case(row,obs))
    summary = dict(all=summarize(rows),by_retrieval={g:summarize([r for r in rows if r['retrieval']==g])
                   for g in sorted({r['retrieval'] for r in rows})},by_trace={r['trace_id']:summarize([r]) for r in rows},
                   mean_latency_ms=avg(v['latency_ms'] for v in obs.values()),
                   peak_allocated_mib=max(v['measurement']['peak_vram_mb'] for v in obs.values()),
                   predictions_sha256=sha256_file(d/'run/predictions.jsonl'))
    write_jsonl(d/'case_results.jsonl',rows)
    write_json(d/'summary.json',summary)
    print(stage,summary['all'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=('lake','fresh'))
    score(cli.parse_args().stage)
