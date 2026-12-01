import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_residual_origin_control_v2 import upstream,decisions


def test_missing_edge_is_not_propagation_or_authority():
    row=dict(observed_nodes=['s0001','s0002'],edges=[])
    assert upstream(row,'s0002')==('s0001',False)
    assert upstream(row,'s0001')==(None,False)
    row['edges']=[dict(source='s0001',target='s0002',accepted=True)]
    assert upstream(row,'s0002')==('s0001',True)


def test_origin_uncertainty_and_graph_controls_are_separate():
    row=dict(base_answer=dict(choice='s0001'))
    old=dict(selected=dict(strict_text_local_position='s0001',consensus='s0002',strict_then_consensus='s0002'))
    d=decisions(row,old,dict(credible_parent=True),'unclear','introduced')
    assert d['strict_graph_verified']=='s0001' and d['strict_edge_gate']=='s0002'
    d=decisions(row,old,dict(credible_parent=False),'propagated','introduced')
    assert d['strict_graph_verified']=='s0001' and d['strict_verified_without_edge']=='s0002'
    d=decisions(row,old,dict(credible_parent=True),'introduced','propagated')
    assert d['strict_graph_verified']=='s0001'


def test_existing_strict_decision_is_not_overridden():
    row=dict(base_answer=dict(choice='s0001'))
    old=dict(selected=dict(strict_text_local_position='s0003',consensus='s0002',strict_then_consensus='s0003'))
    d=decisions(row,old,dict(credible_parent=True),'introduced','introduced')
    assert all(v=='s0003' for k,v in d.items() if k!='p3_kev')
