from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_uncertain_initial_graph import infer,diagnose


def test_wrong_initial_observation_does_not_prune_true_world_with_joint_budget():
    vectors=[(False,),(True,)];answers=[(False,False,False),(True,True,True)];sources=[0,1]
    r=diagnose((True,),vectors,answers,sources,0,True)
    assert r['initial_truth_preserved'] and r['roots']==[0]
    hard=diagnose((True,),vectors,answers,sources,0,False)
    assert hard['falsely_unique'] and not hard['initial_truth_preserved']


def test_initial_mismatch_uses_error_budget_instead_of_resetting_it():
    ids,mm=infer((True,),[(False,),(True,)],None,None,True)
    assert ids==(0,1) and mm=={0:1,1:0}
