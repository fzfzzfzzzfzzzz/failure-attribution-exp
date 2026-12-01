import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_repair_chain_dp import counted_roots, property_counts, replay


def test_independent_equal_bad_write_is_not_collapsed_into_copy():
    assert property_counts(['yes']*3,['unknown']*2)=={1:1,2:1,3:2}


def test_joint_repair_is_latest_surviving_property_assignment():
    assert counted_roots([['yes']*3,['no','yes','yes']],[['inherit']*2,['overwrite','inherit']])=={'s0002':1}


def test_inconsistency_and_possible_success_are_distinct():
    assert counted_roots([['yes','no']],[['inherit']])=={}
    assert counted_roots([['no','unclear']],[['unknown']])=={'no_failure':2,'s0002':1}


def test_unknown_active_answers_do_not_constrain():
    r=replay([['yes']*3],[['unknown']*2],{'s0001':.7,'s0002':.2,'s0003':.1,'unclear':0.},'source_selective','test')
    assert r['roots']==['s0001','s0002','s0003'] and r['initial_worlds']==r['remaining_worlds']==4
