"""Post-seal training/development coverage audit; changes no prediction or protocol."""
import argparse
from collections import Counter
import json
from pathlib import Path
from p3f_common import ROOT, OUT
from fa_exp.io import read_jsonl,write_json,write_jsonl,sha256_file
from p5_transport_calibrate import verify_features
from p5_typed_paths_v2 import relation


def run(output):
    from prepare_p3_pilot import selected_labels
    verify_features()
    output.mkdir(parents=True,exist_ok=False)
    report={}
    for split in ('train','dev'):
        path=ROOT/f'results/p5_transport_v1/features/{split}_features.jsonl'
        rows=list(read_jsonl(path))
        labels=selected_labels({r['trace_id'] for r in rows}) if split=='train' else {r['trace_id']:r for r in read_jsonl(OUT/'evaluation/lr2e-5_s42/dev/scored_predictions.jsonl')}
        scored=[]
        for row in rows:
            gold=set(labels[row['trace_id']]['gold_step_ids'])
            base=row['base_answer']['choice'];prob=row['base_answer']['probabilities']
            top3=sorted(prob,key=prob.get,reverse=True)[:3]
            correct=base in gold;pool_hit=bool(gold & set(row['pool']))
            review=row['route']=='review'
            relations={g:relation(row['edges'],base,g,True) for g in sorted(gold & set(row['nodes']))}
            recoverable=not correct and review and pool_hit
            reason=('base_correct' if correct else 'protected_error' if row['route']=='protected'
                else 'no_review_path' if not review else 'gold_outside_pool' if not pool_hit else 'recoverable_with_fixed_protocol')
            scored.append(dict(trace_id=row['trace_id'],group_id=row['group_id'],framework=row['framework'],
                partition=row['calibration_partition'],route=row['route'],base_correct=correct,
                gold_in_top3=bool(gold&set(top3)),gold_in_pool=pool_hit,gold_visible=bool(gold&set(row['nodes'])),
                gold_probability_mass=sum(prob.get(g,0) for g in gold),recoverable=recoverable,reason=reason,
                gold_relations=relations,accepted_edges=sum(e['accepted'] for e in row['edges']),
                total_edges=len(row['edges']),base_confidence=prob[base]))
        def summary(rr):
            return dict(n=len(rr),base_step=sum(r['base_correct'] for r in rr),
                reasons=dict(Counter(r['reason'] for r in rr)),review=sum(r['route']=='review' for r in rr),
                fixed_oracle=sum(r['base_correct'] or r['recoverable'] for r in rr),
                gold_in_top3=sum(r['gold_in_top3'] for r in rr),gold_in_pool=sum(r['gold_in_pool'] for r in rr),
                graph_added_recoverable=sum(r['recoverable'] and not r['gold_in_top3'] for r in rr),
                recoverable_groups=len({r['group_id'] for r in rr if r['recoverable']}),
                recoverable_relations=dict(Counter(rel for r in rr if r['recoverable'] for rel in r['gold_relations'].values())))
        report[split]=dict(overall=summary(scored),by_partition={p:summary([r for r in scored if r['partition']==p]) for p in sorted({r['partition'] for r in scored})},
            by_framework={f:summary([r for r in scored if r['framework']==f]) for f in sorted({r['framework'] for r in scored})},features_sha256=sha256_file(path))
        write_jsonl(output/f'{split}_cases.jsonl',scored)
    report.update(source_sha256=sha256_file(__file__),new_model_calls=0,
        scope='Post-seal descriptive error audit only. Labels never enter requests; no new predictions or changed gates. Training data were seen by P3.')
    write_json(output/'metrics.json',report)
    print(json.dumps({k:v['overall'] for k,v in report.items() if k in ('train','dev')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
