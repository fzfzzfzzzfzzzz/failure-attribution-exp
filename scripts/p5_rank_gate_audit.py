"""Descriptive saved-score argmax versus frozen gate; never promotion evidence."""
import argparse
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_transport_calibrate import evaluate

PARENT=ROOT/'results/p5_root_risk_v1'


def main(output):
    paths={'validation':PARENT/'calibration/validation_decisions.jsonl',
           'dev':PARENT/'development/decisions.jsonl'}
    features={s:list(read_jsonl(PARENT/f'features/{s}.jsonl')) for s in ('train','dev')}
    groups={'validation':[r for r in features['train'] if r['calibration_partition']=='validation'],
            'dev':features['dev']}
    selection=read_json(PARENT/'calibration/selection.json')
    if sha256_file(PARENT/'calibration/fitted_before_validation.json')!=selection['fitted_sha256']:
        raise ValueError('fitted model changed')
    output.mkdir(parents=True,exist_ok=False);decisions={}
    for split,path in paths.items():
        old={r['trace_id']:r for r in read_jsonl(path)};pending=[]
        for row in groups[split]:
            r=old[row['trace_id']];base=row['base_answer']['choice'];choices={'p3_kev':base}
            for arm,scores in r['scores'].items():
                if scores and set(scores)!=set(row['pool']):raise ValueError('pool mismatch')
                if row['route']!='review' and scores:raise ValueError('route changed')
                choices[arm+'_gated']=r['selected'].get(arm+'_raw',r['selected'][arm])
                choices[arm+'_argmax']=max(row['pool'],key=lambda c:scores[c]) if scores else base
            pending.append(dict(trace_id=row['trace_id'],selected=choices,scores=r['scores']))
        decisions[split]=pending;write_jsonl(output/f'{split}_decisions.jsonl',pending)
    write_json(output/'seal.json',dict(source_sha256=sha256_file(__file__),
        parents={str(p.relative_to(ROOT)):sha256_file(p) for p in paths.values()},
        decisions={s:sha256_file(output/f'{s}_decisions.jsonl') for s in decisions},
        scope='Already observed scores; descriptive only. No refit, threshold search, model calls or heldout promotion.'))
    from prepare_p3_pilot import selected_labels
    metrics={};scored=[]
    for split,rows in groups.items():
        labels=selected_labels({r['trace_id'] for r in rows});metrics[split]={}
        for method in decisions[split][0]['selected']:
            metrics[split][method],ss=evaluate(rows,{r['trace_id']:r['selected'][method] for r in decisions[split]},labels)
            scored.extend({**r,'split':split,'method':method} for r in ss)
    write_jsonl(output/'scored.jsonl',scored)
    report=dict(metrics=metrics,new_model_calls=0,heldout_allowed=False,
        limitation='Diagnostic argmax changes the original gate. It cannot replace the frozen I71 primary or count as independently confirmed improvement.')
    write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
