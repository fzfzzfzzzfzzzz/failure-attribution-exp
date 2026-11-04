from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_p2 import paired


def rows(values):
    return [dict(trace_id=str(i),agent_correct=v,step_correct=v,joint_correct=v) for i,v in enumerate(values)]


def test_paired_equal_predictions_have_zero_difference_and_shared_intervals():
    a=rows([True,False,True,False]);result=paired(a,a)
    for r in result.values():
        assert r['point']==r['low']==r['high']==0 and r['mcnemar_exact_two_sided_p']==1


def test_paired_difference_direction_is_qwen_minus_kev():
    good=rows([True]*8);bad=rows([False]*8)
    gain=paired(bad,good);loss=paired(good,bad)
    for axis in gain:
        assert gain[axis]['point']==gain[axis]['low']==gain[axis]['high']==1
        assert loss[axis]['point']==-1
        assert gain[axis]['qwen_only_correct']==8 and gain[axis]['kev_only_correct']==0
        assert gain[axis]['mcnemar_exact_two_sided_p']==2/256
