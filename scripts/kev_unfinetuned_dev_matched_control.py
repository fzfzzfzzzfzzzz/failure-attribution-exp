"""Replay the project's tuned Kev on the same public dev graphs and original two walks."""
from collections import Counter
import json
from pathlib import Path

from kev_recursive_full_run import ROOT, full_walk, complete_state, check
from kev_recursive_train_run import request_key
from p2_common import body_hash
from fa_exp.io import read_json, read_jsonl, sha256_file, write_json
from fa_exp.prompts.build import Encoder

DEV = ROOT/'results/kev_unfinetuned_dev'
PAIR = ROOT/'results/kev_dev_pair_interval_20261128'
REC = ROOT/'results/kev_dev_recursive_interval_20261128'
BASE = ROOT/'results/p3_formal_v1/evaluation/lr2e-5_s42/dev/predictions.jsonl'
ARMS = ('dependency','temporal')


def main():
    pair_freeze = read_json(PAIR/'freeze.json')
    rec_freeze = read_json(REC/'freeze.json')
    pair_seal = read_json(PAIR/'sealed.json')
    rec_seal = read_json(REC/'sealed.json')
    dm = read_json(DEV/'public_manifest.json')
    sha = {str(p.relative_to(ROOT)).replace('\\','/'): sha256_file(p) for p in [
        BASE, PAIR/'native_pairs.jsonl', REC/'new_native.jsonl', DEV/'public_inputs.jsonl',
        DEV/'evaluation/dev_labels.jsonl',DEV/'base_predictions.jsonl',REC/'freeze.json',
        Path(__file__).with_name('kev_recursive_full_run.py'),Path(__file__).with_name('kev_recursive_train_run.py')]}
    assert sha256_file(BASE)==rec_freeze['original']
    assert sha256_file(PAIR/'native_pairs.jsonl')==pair_seal['outputs']==rec_freeze['old_native']
    assert sha256_file(REC/'new_native.jsonl')==rec_seal['native']
    assert sha256_file(REC/'freeze.json')==rec_seal['freeze']
    assert sha256_file(DEV/'public_inputs.jsonl')==dm['public_inputs_sha256']
    assert sha256_file(DEV/'evaluation/dev_labels.jsonl')==dm['labels_sha256']
    assert sha256_file(DEV/'base_predictions.jsonl')==dm['base_sha256']
    revision=pair_freeze['revision']
    assert revision==rec_freeze['identity'] and pair_freeze['checkpoint']['tag']=='lr2e-5_s42'
    answers={}
    def put(d, origin):
        key=d['request']
        normalized=dict(key=key, choice=d['choice'],probabilities=d['probabilities'],tokens=d['tokens'],
                        model_revision=d['revision'])
        assert normalized['model_revision']==revision
        if key in answers:
            assert answers[key][0]==normalized
        else:
            answers[key]=normalized,origin
    for d in read_jsonl(PAIR/'native_pairs.jsonl'):
        for v in ('full','window'):
            put(d[v],'archived_pair')
    for d in read_jsonl(REC/'new_native.jsonl'):
        put(d,'archived_neighborhood')
    initial={}
    for r in read_jsonl(BASE):
        tid=r['trace_id']
        raw=read_json(ROOT/'data/processed/p3_formal_v1/dev'/f'{tid}.json')
        assert body_hash(raw)==r['public_request_sha256']
        response=r['response']
        assert response['provenance']['checkpoint_identity']==pair_freeze['checkpoint']
        assert response['provenance']['kernel_environment']['dtype']=='bfloat16'
        a=response['answers']['decisive_step']
        put(dict(request=request_key(raw),choice=a['choice'],probabilities=a['probabilities'],
                 tokens=response['usage']['input_tokens'],revision=response['provenance']['model_revision']), 'archived_global')
        initial[tid]=r
    gold={r['trace_id']:r for r in read_jsonl(DEV/'evaluation/dev_labels.jsonl')}
    captured={}
    use=Counter()
    used=set()
    enc=Encoder(ROOT/read_json(ROOT/'data/splits/p3_formal_v1_freeze.json')['prompt_config']['tokenizer_json'])
    for c in read_jsonl(DEV/'public_inputs.jsonl'):
        tid=c['trace_id']
        r=initial[tid]
        assert r['public_request_sha256']==c['base_request_sha256']
        a=r['response']['answers']['decisive_step']
        scores=a['probabilities']
        assert list(scores)==list(c['criteria']) and a['choice']==r['pred_step_id']
        ranked=sorted(c['criteria'],key=lambda s:(-scores[s],s!=a['choice']))
        c.update(baseline_choice=a['choice'],baseline_probs=scores,baseline_ranked=ranked)
        state=complete_state(c)
        state_tokens=len(enc.ids(state))
        def ask(req):
            key=request_key(req)
            answer,origin=answers[key]
            assert req['state']==state
            criteria=req['questions']['decisive_step']['criteria']
            assert list(criteria)==list(answer['probabilities'])
            check(answer,key,criteria,state_tokens+enc.count_request(dict(req,state='')),revision)
            use[origin]+=1
            used.add(key)
            return answer
        result=full_walk(c,state,ask)
        captured[tid]=dict(baseline=ranked[0],top3=ranked[:3],final=result['predictions'],
                           paths={a:[b['path'] for b in result['branches'][a]] for a in ARMS})
    assert len(captured)==140 and captured.keys()==initial.keys()==gold.keys()
    metrics={}
    for lab,field in [('strict','gold_steps'),('benchmark','benchmark_gold_steps')]:
        denom=len(captured)
        base_hits=top3=0
        totals={arm:Counter(dict(correct=0, wrong_to_correct=0, correct_to_wrong=0,
                                 outside_top3_recovered=0, outside_top3_visited=0, no_move=0)) for arm in ARMS}
        for tid,pr in captured.items():
            g=set(gold[tid][field])
            base=pr['baseline'] in g
            inside=not g.isdisjoint(pr['top3'])
            base_hits+=base
            top3+=inside
            for arm in ARMS:
                p=pr['final'][arm] in g
                paths=pr['paths'][arm]
                m=totals[arm]
                m['correct']+=p
                m['wrong_to_correct']+=p and not base
                m['correct_to_wrong']+=base and not p
                m['outside_top3_recovered']+=p and not inside
                m['outside_top3_visited']+=not inside and any(not g.isdisjoint(path) for path in paths)
                m['no_move']+=all(len(path)==1 for path in paths)
        metrics[lab]=dict(denominator=denom,baseline_correct=base_hits,top3=top3,outside_top3=denom-top3,**totals)
    payload=dict(model_revision=revision,checkpoint=pair_freeze['checkpoint'],protocol='unabridged original full_walk; retained initial top1 when all three paths stayed; deduplicated endpoint final',
                 unique_replayed=len(used),logical_replays_by_source=use,new_model_calls=0,
                 file_sha256=sha,metrics=metrics,per_trace=captured)
    write_json(DEV/'evaluation/matched_tuned_control.json',payload)
    print(json.dumps(dict(unique_replayed=len(used),logical=use,metrics=metrics)))


if __name__=='__main__':
    main()
