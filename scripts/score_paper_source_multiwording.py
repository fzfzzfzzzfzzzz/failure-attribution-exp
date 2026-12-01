"""Measure matched source shifts against within-trace wording variability."""
from collections import Counter
from itertools import combinations
from statistics import mean, median

from paper_source_multiwording import BLIND, CONFIG, DEST, PREVIOUS, ROOT, body_hash, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from score_paper_source_rewrite import compare


def load_observed(seal):
    plan = read_json(DEST/'public_plan.json')
    run = DEST/'run'
    status = read_json(run/'status.json')
    if (status['status'] != 'completed_model_calls' or status['plan_sha256'] != seal['plan'] or
            status['split'] != 'train' or status['own_live_children'] or read_json(run/'gpu_after.json')['own_live_children']
            or status['prediction_sha256'] != sha256_file(run/'predictions.jsonl')):
        raise ValueError('Run integrity or cleanup check failed')
    identity = {**plan['checkpoint'], 'tag':plan['tag'], 'protocol_hash':plan['p3_protocol_hash']}
    observed = {}
    for call, raw in zip(plan['cases'], read_jsonl(run/'predictions.jsonl'), strict=True):
        key = call['trace_id']
        resp = raw['response']
        if (key != raw['trace_id'] or key in observed or call['request_sha256'] != body_hash(call['request'])
                or resp['usage']['input_tokens'] != call['input_tokens'] or call['input_tokens'] > plan['budget']
                or any(resp['provenance']['checkpoint_identity'][k] != v for k,v in identity.items())):
            raise ValueError('Runtime request or model identity mismatch: '+key)
        answer = resp['answers']['decisive_step']
        p = answer['probabilities']
        if (set(p) != set(call['request']['questions']['decisive_step']['criteria'])
                or not all(0 <= x <= 1 for x in p.values()) or abs(sum(p.values())-1) > .002
                or p[answer['choice']] != max(p.values())):
            raise ValueError('Invalid native distribution: '+key)
        observed[key] = dict(choice=answer['choice'], probabilities=p, latency_ms=raw['latency_ms'],
                             input_tokens=call['input_tokens'], measurement=resp['measurement'])
    if len(observed) != 72:
        raise ValueError('Unexpected number of calls')
    return observed, status['prediction_sha256']


def summarize_metric(metric, paired, within):
    source = [c[metric] for c in paired]
    wording = [c[metric] for c in within]
    return dict(source=mean(source), wording=mean(wording), difference=mean(source)-mean(wording),
                max_wording=max(wording), above_max_wording=sum(x>max(wording) for x in source))


def score():
    seal = read_json(DEST/'freeze.json')
    audit = [(DEST/'public_plan.json','plan'), (DEST/'design.jsonl','design'), (CONFIG,'config'),
             (ROOT/'scripts/paper_source_multiwording.py','script'), (BLIND/'manifest.json','blind_manifest'),
             (PREVIOUS/'case_results.jsonl','previous_originals')]
    if any(sha256_file(path) != seal[key] for path,key in audit):
        raise ValueError('A frozen artifact changed')
    observed, prediction_hash = load_observed(seal)
    old = {r['trace_id']:r['responses']['original'] for r in read_jsonl(PREVIOUS/'case_results.jsonl')}
    cfg = read_json(CONFIG)
    records = []
    for design in read_jsonl(DEST/'design.jsonl'):
        tid = design['trace_id']
        responses = {}
        for key in design['hashes']:
            raw = observed[tid+'__'+key]
            p = raw['probabilities']
            responses[key] = dict(**raw, margin=round(p[design['a']]-p[design['b']],8))
        original = responses['original']
        n = cfg['n_pairs']
        pkeys = ['paraphrase'+str(i) for i in range(1,n+1)]
        skeys = ['source'+str(i) for i in range(1,n+1)]
        matched = [compare(responses[p], responses[s]) for p,s in zip(pkeys,skeys,strict=True)]
        within = [dict(keys=[p,q], **compare(responses[p],responses[q])) for p,q in combinations(pkeys,2)]
        stats = {m:summarize_metric(m, matched, within) for m in ('total_variation','abs_margin_change')}
        centroid_tv = sum(abs(mean(responses[p]['probabilities'][step] for p in pkeys)
                          -mean(responses[s]['probabilities'][step] for s in skeys)) for step in design['candidates'])/2
        vs_original = {key:compare(original,responses[key]) for key in pkeys+skeys}
        freq = {arm:dict(Counter(responses[k]['choice'] for k in keys))
                for arm,keys in [('paraphrase',pkeys),('source',skeys)]}
        focus = {}
        if tid in cfg['focus']:
            spec = cfg['focus'][tid]
            for key,r in responses.items():
                probs = r['probabilities']
                if 'branch' in spec:
                    mass = sum(probs[k] for k in spec['branch'])
                    focus[key] = dict(color_mass=round(mass,8), color_top1=r['choice'] in spec['branch'],
                                      first_color_step_top1=r['choice']==spec['branch'][0])
                else:
                    gap = probs[spec['reviewer']]-probs[spec['architect']]
                    focus[key] = dict(reviewer_minus_architect=round(gap,8), architect_top1=r['choice']==spec['architect'])
        records.append(dict(**design, responses=responses, original_reproduced=old[tid]['probabilities']==original['probabilities']
                            and old[tid]['choice']==original['choice'], matched=matched, within_paraphrases=within,
                            versus_original=vs_original, metrics=stats, centroid_tv=centroid_tv, top1=freq, focus=focus))
    write_jsonl(DEST/'case_results.jsonl', records)
    def aggregate(rows):
        out = {}
        for metric in ('total_variation','abs_margin_change'):
            vals = [r['metrics'][metric] for r in rows]
            out[metric] = dict(groups=len(vals), mean_source=mean(v['source'] for v in vals),
                               mean_wording=mean(v['wording'] for v in vals), mean_difference=mean(v['difference'] for v in vals),
                               median_difference=median(v['difference'] for v in vals), positive=sum(v['difference']>0 for v in vals),
                               above_max_wording=sum(v['above_max_wording'] for v in vals))
        return out
    summary = dict(groups=len(records), new_pairs=len(records)*cfg['n_pairs'], calls=len(observed),
                   original_reproduced=sum(r['original_reproduced'] for r in records), all_groups=aggregate(records),
                   without_focus=aggregate([r for r in records if r['trace_id'] not in cfg['focus']]),
                   mean_centroid_tv=mean(r['centroid_tv'] for r in records),
                   mean_latency_ms=mean(v['latency_ms'] for v in observed.values()),
                   peak_allocated_mib=max(v['measurement']['peak_vram_mb'] for v in observed.values()),
                   prediction_sha256=prediction_hash, case_results_sha256=sha256_file(DEST/'case_results.jsonl'))
    write_json(DEST/'summary.json',summary)
    print(summary)


if __name__ == '__main__':
    score()
