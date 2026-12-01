"""Descriptive paired task-cluster bootstrap; not selection-adjusted confirmation."""
import argparse
import json
from pathlib import Path
import numpy as np
from p3f_common import ROOT
from fa_exp.io import read_jsonl,write_json,sha256_file

PARENT=ROOT/'results/p5_prefix_consensus_v1/comparison/scored.jsonl'
FEATURES=ROOT/'results/p5_transport_v1/features/dev_features.jsonl'
PAIRS=(('strict_text_local_position','p3_kev'),('strict_then_consensus','strict_text_local_position'),
       ('strict_then_consensus','p3_kev'),('qwen_gated','p3_kev'),('consensus','p3_kev'))


def audit(output):
    rows=list(read_jsonl(FEATURES));by_method={}
    for r in read_jsonl(PARENT):
        if r['partition']=='dev':by_method.setdefault(r['method'],{})[r['trace_id']]=r
    wanted={r['trace_id'] for r in rows}
    if any(set(by_method[m])!=wanted for pair in PAIRS for m in pair):raise ValueError('paired population mismatch')
    groups=sorted({r['group_id'] for r in rows});indices={g:[r['trace_id'] for r in rows if r['group_id']==g] for g in groups}
    sizes=np.array([len(indices[g]) for g in groups]);rng=np.random.default_rng(20261114)
    draws=rng.integers(0,len(groups),size=(10000,len(groups)));denominators=sizes[draws].sum(axis=1);comparisons=[]
    for new,old in PAIRS:
        for metric in ('step_correct','joint_correct'):
            delta=np.array([sum(int(by_method[new][k][metric])-int(by_method[old][k][metric]) for k in indices[g]) for g in groups])
            values=delta[draws].sum(axis=1)/denominators;ci=np.quantile(values,[.025,.975]).tolist()
            gain=sum(not by_method[old][k][metric] and by_method[new][k][metric] for k in wanted)
            loss=sum(by_method[old][k][metric] and not by_method[new][k][metric] for k in wanted)
            comparisons.append(dict(new=new,old=old,metric=metric,n=len(rows),groups=len(groups),gains=gain,losses=loss,
                delta_count=int(delta.sum()),delta_accuracy=float(delta.sum()/len(rows)),task_cluster_percentile_interval_95=ci,
                groups_with_nonzero_net_delta=int(np.count_nonzero(delta))))
    result=dict(comparisons=comparisons,seed=20261114,bootstrap_replicates=10000,
        source_sha256=sha256_file(__file__),parent_sha256=sha256_file(PARENT),features_sha256=sha256_file(FEATURES),
        scope='All tasks resampled as clusters, keeping paired predictions and within-task trajectories together. Percentile intervals describe empirical cluster resampling of these fixed predictions. Repeated development selection is NOT corrected; these are not confirmatory significance or future coverage guarantees. No method is promoted by this audit.',
        new_model_calls=0,heldout_allowed=False)
    output.mkdir(parents=True,exist_ok=False);write_json(output/'metrics.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);audit(p.parse_args().output)
