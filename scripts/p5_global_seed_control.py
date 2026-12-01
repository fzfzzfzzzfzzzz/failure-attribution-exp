"""Offline, fixed-pool ensemble control using three already executed P3 seeds."""
import argparse
import json
import math
from pathlib import Path
from p3f_common import ROOT, OUT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from p5_pair_consistency import development_records
from p5_union_pilot import choose_review

TAGS = ('lr2e-5_s42', 'lr2e-5_s43', 'lr2e-5_s44')


def distribution(answers, pool, geometric=False):
    if not pool or any(not set(pool) <= set(a['probabilities']) for a in answers):
        raise ValueError('missing fixed candidate')
    scores = {s:(math.exp(sum(math.log(max(a['probabilities'][s], 1e-12)) for a in answers)/len(answers))
        if geometric else sum(a['probabilities'][s] for a in answers)/len(answers)) for s in pool}
    total = sum(scores.values())
    p = {s:v/total for s,v in scores.items()}
    return dict(choice=max(p,key=p.get), probabilities=p)


def run(output):
    from p5_transport_calibrate import evaluate
    _, records = development_records()
    features = {r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_transport_v1/features/dev_features.jsonl')}
    old = {r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_observation_position_v1/development/decisions.jsonl')}
    raw = {}; parents = {}; protocol = digest(frozen())
    for tag in TAGS:
        directory = OUT/'evaluation'/tag/'dev'
        manifest = read_json(directory/'run_manifest.json'); completed=read_json(directory/'completed.json')
        rows = {r['trace_id']:r for r in read_jsonl(directory/'predictions.jsonl')}
        if (completed['status']!='completed_actual_attempts' or completed['valid']!=140
                or completed['protocol_hash']!=protocol or set(rows)!=set(features)
                or set(manifest['trace_ids'])!=set(features)):
            raise ValueError('historical completed run/protocol membership differs')
        raw[tag]=rows
        parents[tag]={n:sha256_file(directory/n) for n in ('predictions.jsonl','run_manifest.json','completed.json')}
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'freeze.json',dict(source_sha256=sha256_file(__file__),parents=parents,
        feature_sha256=sha256_file(ROOT/'results/p5_transport_v1/features/dev_features.jsonl'),
        primary='all-seed conditional argmax agreement plus geometric mean .55/.15',
        candidate_pool='original seed42 fixed pool',routing='original seed42 fixed route',
        combination='Existing I35 symbolic/semantic replacement takes priority; otherwise primary ensemble.',
        controls=['seed42','arithmetic','geometric'],no_seed_selection=True,new_model_calls=0))
    pending=[]
    for r in records:
        key=r['trace_id'];base=r['base_answer']['choice'];pool=r['pool']
        three=[raw[tag][key] for tag in TAGS]
        if r['base_answer']!=three[0]['response']['answers']['decisive_step']:
            raise ValueError('historical seed42 does not exactly match frozen current base')
        for field in ('public_request_sha256','candidate_order','input_tokens'):
            if any(x[field]!=three[0][field] for x in three):raise ValueError('seed inputs differ')
        answers=[x['response']['answers']['decisive_step'] for x in three]
        summaries={};selected={m:base for m in ('seed42','arithmetic','geometric','unanimous')}
        if r['route']=='review':
            summaries={m:distribution(aa,pool,geo) for m,aa,geo in (
                ('seed42',[answers[0]],False),('arithmetic',answers,False),('geometric',answers,True))}
            selected.update({m:choose_review(base,a) for m,a in summaries.items()})
            agreement=all(distribution([a],pool)['choice']==summaries['geometric']['choice'] for a in answers)
            selected['unanimous']=selected['geometric'] if agreement else base
        else:agreement=None
        prior=old[key]['selected']['expanded_combined']
        selected.update(p3_kev=base,expanded_combined=prior,
            combined=prior if prior!=base else selected['unanimous'])
        pending.append(dict(trace_id=key,selected=selected,route=r['route'],pool=pool,
            summaries=summaries,all_seed_top_agreement=agreement,
            additional_historical_model_ms=sum(x['model_wall_ms'] for x in three[1:]) if r['route']=='review' else 0))
    write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seal.json',dict(freeze_sha256=sha256_file(output/'freeze.json'),
        decisions_sha256=sha256_file(output/'decisions.jsonl'),private_labels_read=False))
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/TAGS[0]/'dev/scored_predictions.jsonl')}
    metrics={};scored=[]
    for method in pending[0]['selected']:
        metrics[method],rr=evaluate(list(features.values()),{r['trace_id']:r['selected'][method] for r in pending},labels)
        scored.extend({**r,'method':method} for r in rr)
    b=metrics['p3_kev'];c=metrics['expanded_combined'];u=metrics['unanimous'];combo=metrics['combined']
    report=dict(metrics=metrics,actual_new_calls=0,historical_actual_calls_available=420,
        additional_model_calls_needed_for_routed_deployment=2*sum(r['route']=='review' for r in pending),
        mean_added_historical_model_ms=sum(r['additional_historical_model_ms'] for r in pending)/140,
        peak_historical_allocated_mib=max(x['peak_vram_mb'] for rows in raw.values() for x in rows.values()),
        heldout_allowed=(u['step']>b['step'] and u['joint']>=b['joint'] and not u['harmed']
            and combo['step']>c['step'] and combo['joint']>=c['joint'] and not combo['harmed']),
        source_sha256=sha256_file(__file__),
        scope='Offline variance control, not new graph algorithm. Historical model time excludes checkpoint loading. Fixed evidence/pools/gates; no training.')
    write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
