import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_repair_response_audit import rollout,source,active_success_queries


def test_same_observation_different_earliest_successful_repairs():
    assert rollout((0,0))==rollout((1,0))==rollout((0,1))==[1,1,1]
    assert [source(r) for r in ((0,0),(1,0),(0,1))]==[0,1,2]


def test_suffix_is_recomputed_under_repair():
    assert rollout((0,0),0)==[0,0,0]
    assert rollout((1,0),0)==[0,1,1]
    assert rollout((1,0),1)==[1,0,0]


def test_exact_intervention_oracle_not_observational_vote():
    assert active_success_queries((0,0))[0]==0
    assert active_success_queries((1,0))[0]==1
    assert active_success_queries((1,1))[0]==2
