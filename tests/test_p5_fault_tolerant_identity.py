from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_fault_tolerant_identity import diagnose,update


def test_three_distinct_observations_can_correct_one_bad_answer():
    answers=[(False,False,False),(True,True,True)];sources=[0,1]
    for truth in (0,1):
        for flip in (0,1,2):
            r=diagnose([0,1],answers,sources,1,truth,flip_at=flip)
            assert r['roots']==[sources[truth]] and r['truth_preserved']


def test_insufficient_separation_abstains_instead_of_certifying_wrong_root():
    r=diagnose([0,1],[(False,False),(True,True)],[0,1],1,0,flip_at=0)
    assert r['roots']==[0,1] and not r['falsely_unique']


def test_unknown_preserves_worlds_and_error_counts():
    ids,m=update([0,1],{0:0,1:1},[(False,),(True,)],0,None,1)
    assert ids==(0,1) and m=={0:0,1:1}
