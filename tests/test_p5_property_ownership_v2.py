import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_property_ownership_v2 import ownership_worlds
from p5_fresh_repair_stress import authored_labels,VARIANTS


def test_same_state_independent_assignment_changes_repair_source():
    states=[['yes','yes','yes'],['no','yes','no']]
    assert ownership_worlds(states,[['inherit','inherit'],['overwrite','overwrite']])[0]=='s0001'
    assert ownership_worlds(states,[['inherit','overwrite'],['overwrite','overwrite']])[0]=='s0003'


def test_inconsistent_facts_abstain_instead_of_discarding_a_reader():
    choice,audit=ownership_worlds([['no','yes','yes']],[['inherit','inherit']])
    assert choice=='unclear'
    assert audit['empty_consistency_set']


def test_perfect_observations_reproduce_all_declared_interventions():
    for variant in VARIANTS:
        label=authored_labels(variant)
        states=[label['presence'][q] for q in ('c1','c2')]
        ownership=[['unknown' if op is None else 'inherit' if op[q] is None else 'overwrite' for op in label['declared_operations'][1:]] for q in range(2)]
        assert ownership_worlds(states,ownership)[0]==label['source']


def test_unknown_ownership_preserves_multiple_response_worlds():
    choice,audit=ownership_worlds([['yes','yes','yes']],[['unknown','unknown']])
    assert choice=='unclear'
    assert audit['possible_earliest_repairs']==['s0001','s0002','s0003']
