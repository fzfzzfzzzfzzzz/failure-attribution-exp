"""Public P3 inference contract and supervised loss targets kept separate."""
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import digest,sha256_file
from p2_common import public_actor


def joint_targets(trace,label,request):
    agents={public_actor(a).casefold() for a in label['gold_agent_ids']}
    steps=set(label['gold_step_ids']);keys=request['questions']['decisive_step']['criteria']
    positives=[s['step_id'] for s in trace['steps'] if s['step_id'] in keys and s['step_id'] in steps and public_actor(s['agent_id']).casefold() in agents]
    if not positives:raise ValueError('no coherent supervised Agent/Step pair')
    return {s:1/len(positives) for s in positives}


def training_record(trace,label,request,group):
    target=joint_targets(trace,label,request)
    q=copy.deepcopy(request['questions']['decisive_step'])
    # Native materialize requires a scalar label even with a soft target. This
    # schema anchor has no role in the loss: native question_loss reads target.
    q.update(label=next(iter(target)),target=target,src='failure_attribution_choice')
    return dict(state=request['state'],questions={'decisive_step':q},
        _meta=dict(id=trace['trace_id'],group_id=group,source='fa_pro_'+trace['subset'],split='train',variant='clean'))


def question_features(query):
    words=re.findall(r'\w+',unicodedata.normalize('NFKC',query).casefold())
    norm=' '.join(words)
    shingles={' '.join(words[i:i+5]) for i in range(max(1,len(words)-4))}
    return norm,shingles


def public_file_ids(query):
    return {x.lower() for x in re.findall(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}',query)}


P3_SOURCE_FILES=['p3_common.py','prepare_p3_pilot.py','validate_p3_contract.py','train_p3_native.py','serve_kev_p3.py','p3_eval_worker.py','run_p3_pilot.py']


def p3_source_hash(root=ROOT):
    names=P3_SOURCE_FILES+['run_p2.py','p2_common.py']
    return digest({n:sha256_file(Path(root)/'scripts'/n) for n in names})
