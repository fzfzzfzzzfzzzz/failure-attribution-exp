"""Verify the real model outputs and score the frozen rewrite contrasts."""
from statistics import mean, median

from paper_source_rewrite import CONFIG, DEST, PRIOR, BLIND, body_hash, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from p3f_common import ROOT


def compare(first, second):
    p, q = first['probabilities'], second['probabilities']
    dm = second['margin'] - first['margin']
    return dict(margin_change=round(dm, 8), abs_margin_change=round(abs(dm), 8),
                total_variation=round(sum(abs(q[k] - p[k]) for k in p) / 2, 8),
                changed_choice=first['choice'] != second['choice'])


def score():
    seal = read_json(DEST / 'freeze.json')
    paths = [(DEST/'public_plan.json','plan'), (DEST/'design.jsonl','design'), (CONFIG,'config'),
             (ROOT/'scripts/paper_source_rewrite.py','script'), (BLIND/'manifest.json','blind_manifest'),
             (PRIOR/'case_results.jsonl','prior_results')]
    if any(sha256_file(path) != seal[key] for path, key in paths):
        raise ValueError('Freeze verification failed')
    plan = read_json(DEST / 'public_plan.json')
    run = DEST / 'run'
    status = read_json(run / 'status.json')
    if (status['status'] != 'completed_model_calls' or status['plan_sha256'] != seal['plan']
        or status['split'] != 'train' or status['own_live_children'] or read_json(run/'gpu_after.json')['own_live_children']
        or status['prediction_sha256'] != sha256_file(run/'predictions.jsonl')):
        raise ValueError('Model run incomplete or still has children')
    outcomes = {}
    expected = {**plan['checkpoint'], 'tag': plan['tag'], 'protocol_hash': plan['p3_protocol_hash']}
    for call, raw in zip(plan['cases'], read_jsonl(run/'predictions.jsonl'), strict=True):
        tid = raw['trace_id']
        resp = raw['response']
        if (tid != call['trace_id'] or tid in outcomes or body_hash(call['request']) != call['request_sha256']
            or call['input_tokens'] != resp['usage']['input_tokens'] or call['input_tokens'] > plan['budget']
            or any(resp['provenance']['checkpoint_identity'][k] != v for k,v in expected.items())):
            raise ValueError('Runtime input, order, or model differs')
        ans = resp['answers']['decisive_step']
        p = ans['probabilities']
        criteria = call['request']['questions']['decisive_step']['criteria']
        if (set(p) != set(criteria) or not all(0 <= x <= 1 for x in p.values())
            or abs(sum(p.values())-1) > .002 or p[ans['choice']] != max(p.values())):
            raise ValueError('Invalid native probability vector')
        outcomes[tid] = dict(choice=ans['choice'], probabilities=p, latency_ms=raw['latency_ms'],
                             tokens=call['input_tokens'], measurement=resp['measurement'])
    if len(outcomes) != 24:
        raise ValueError('Missing requests')
    prior = {r['trace_id']:r for r in read_jsonl(PRIOR/'case_results.jsonl')}
    contrasts = dict(paraphrase_vs_original=('original','paraphrase'), source_vs_original=('original','source_rewrite'),
                     source_vs_paraphrase=('paraphrase','source_rewrite'))
    arms = read_json(CONFIG)['arms']
    records = []
    for design in read_jsonl(DEST/'design.jsonl'):
        tid = design['trace_id']
        arms_out = {}
        for arm in arms:
            resp = outcomes[tid+'__'+arm]
            p = resp['probabilities']
            a, b = design['a'], design['b']
            arms_out[arm] = dict(**resp, margin=round(p[a]-p[b], 8), pa=p[a], pb=p[b])
        comparisons = {name:compare(arms_out[first], arms_out[second]) for name,(first,second) in contrasts.items()}
        old = prior[tid]['responses']['original']
        anchor = arms_out['original']
        records.append(dict(**design, responses=arms_out, contrasts=comparisons,
                            original_reproduced=anchor['probabilities']==old['probabilities'] and anchor['choice']==old['choice']))
    write_jsonl(DEST/'case_results.jsonl', records)
    agg = {}
    for name in contrasts:
        rows = [r['contrasts'][name] for r in records]
        agg[name] = {stat+'_'+m: fn(x[m] for x in rows) for m in ('margin_change','total_variation','abs_margin_change')
                     for stat,fn in [('mean',mean),('median',median)]}
        agg[name]['changed_winners'] = sum(x['changed_choice'] for x in rows)
    effects = [r['contrasts'] for r in records]
    def relative(metric):
        diff = [e['source_vs_original'][metric]-e['paraphrase_vs_original'][metric] for e in effects]
        return dict(greater=sum(x>0 for x in diff), equal=sum(x==0 for x in diff), less=sum(x<0 for x in diff),
                    mean_difference=mean(diff), median_difference=median(diff))
    summary = dict(n_groups=len(records), calls=len(outcomes), original_reproduced=sum(r['original_reproduced'] for r in records),
                   contrasts=agg, source_vs_original_relative_to_paraphrase={m:relative(m) for m in ('abs_margin_change','total_variation')},
                   mean_latency_ms={arm:mean(r['responses'][arm]['latency_ms'] for r in records) for arm in arms},
                   peak_vram_mb=max(r['measurement']['peak_vram_mb'] for r in outcomes.values()),
                   prediction_sha256=status['prediction_sha256'], case_results_sha256=sha256_file(DEST/'case_results.jsonl'))
    write_json(DEST/'summary.json', summary)
    print(summary)


if __name__ == '__main__':
    score()
