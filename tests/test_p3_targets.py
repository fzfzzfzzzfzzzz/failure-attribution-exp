import copy
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p3_common import joint_targets,training_record
from prepare_p3_pilot import overlap_review


def test_ambiguous_round_supervision_preserves_joint_positive_set_and_all_candidates():
    trace=dict(trace_id='unit',subset='debate',steps=[dict(step_id='s0001',agent_id='A'),dict(step_id='s0002',agent_id='B'),dict(step_id='s0003',agent_id='A')])
    label=dict(gold_agent_ids=['A'],gold_step_ids=['s0001','s0002','s0003'])
    request=dict(state='PUBLIC',model='kev-4b',questions={'decisive_step':dict(type='choice',instructions='Choose',criteria={'s0001':'A','s0002':'B','s0003':'A'})})
    original=copy.deepcopy(request);record=training_record(trace,label,request,'group')
    assert request==original
    assert record['questions']['decisive_step']['target']=={'s0001':.5,'s0003':.5}
    assert list(record['questions']['decisive_step']['criteria'])==['s0001','s0002','s0003']
    assert record['state']=='PUBLIC' and 'gold' not in record['state']


def test_public_overlap_quarantines_training_group_without_modifying_reserved_rows():
    identity='a1234567-1234-1234-1234-a12345678901'
    traces={'t1':{'task_query':'Explain one thing '+identity},'t2':{'task_query':'Different task in same group'},'r1':{'task_query':'Use this file for another request '+identity}}
    before=copy.deepcopy(traces)
    findings,quarantine=overlap_review(traces,['t1','t2'],['r1'],{'t1':'g1','t2':'g1'},.8)
    assert set(quarantine)=={'t1','t2'} and findings[0]['reserved_id']=='r1'
    assert traces==before
