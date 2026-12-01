import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_observation_position import select


def test_only_first_visible_observation_is_used():
    observations=[{'step_id':'s0002'},{'step_id':'s0004'}]
    assert select('s0008',['s0002','s0008'],observations)=='s0002'
    assert select('s0008',['s0004','s0008'],observations)=='s0008'


def test_only_backward_changes_within_candidate_pool():
    assert select('s0001',['s0001','s0002'],[{'step_id':'s0002'}])=='s0001'
    assert select('s0002',['s0001','s0002'],[{'step_id':'s0002'}])=='s0002'
    assert select('s0002',['s0001','s0002'],[])=='s0002'
