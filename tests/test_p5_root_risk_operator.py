import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_root_risk_operator import fit,predict,choose,group_fold,feature_vectors

CONFIG=json.loads((Path(__file__).resolve().parents[1]/'configs/p5_root_risk_v1.json').read_text(encoding='utf-8'))


def test_constant_features_fit_known_weighted_rate_and_duplicate_invariance():
    x=[[3,7],[3,7],[3,7]];y=[1,0,0];w=[2,1,1]
    model=fit(x,y,w,.01,CONFIG)
    assert np.allclose(predict(model,x),.5,atol=1e-7)
    duplicate=fit(x+x,y+y,[v/2 for v in w+w],.01,CONFIG)
    assert np.allclose(predict(duplicate,x),predict(model,x),atol=1e-8)


def test_solver_learns_signal_but_retains_base_when_margin_is_small():
    x=[[-2],[-1],[1],[2]];y=[0,0,1,1]
    model=fit(x,y,[1]*4,.001,CONFIG)
    p=predict(model,[[-1],[1]])
    assert p[0]<.1 and p[1]>.9
    assert choose(['a','b'],{'a':.5,'b':.6},'a',CONFIG)=='a'
    assert choose(['a','b'],{'a':.2,'b':.8},'a',CONFIG)=='b'


def test_graph_control_changes_only_graph_features_and_no_self_ancestor():
    row=dict(trace_id='toy',pool=['s0001','s0002','s0003'],nodes=['s0001','s0002','s0003'],
        base_answer=dict(choice='s0001',confidence=.5,probabilities={'s0001':.5,'s0002':.3,'s0003':.2}),
        headers=[dict(step_id=f's000{i}',agent_id='A') for i in (1,2,3)],
        edges=[dict(source='s0001',target='s0002',accepted=True),dict(source='s0002',target='s0003',accepted=True)])
    answer=dict(choice='s0003',probabilities={'s0001':.2,'s0002':.3,'s0003':.5})
    original=feature_vectors(row,answer,CONFIG)
    for seed in CONFIG['permutation_seeds']:
        changed=feature_vectors(row,answer,CONFIG,seed)
        assert changed['probability_position']==original['probability_position']
    assert original['with_graph']['s0001'][-4]==0
    assert original['with_graph']['s0001'][-2]==1
    assert group_fold('same task',CONFIG)==group_fold('same task',CONFIG)
