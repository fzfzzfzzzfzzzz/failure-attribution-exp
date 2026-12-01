import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_operation_dataflow import infer


def test_separate_repair_and_recurrence():
    # Removing one error must not clear another; a later reintroduction starts
    # a fresh episode even when its value matches the old, repaired episode.
    assert infer([['value_b','keep','value_a'],['value_a','value_b','keep']],[0,0])[0]=='s0002'
    assert infer([['value_b','value_a','value_b'],['value_a','value_a','keep']],[0,0])[0]=='s0003'


def test_unknown_is_not_a_pass_and_outside_source_is_not_forced():
    assert infer([['value_b','keep','unknown'],['value_a','value_b','unknown']],[0,0])[0]=='unclear'
    assert infer([['keep','keep','keep'],['value_a','keep','keep']],[0,0])[0]=='unclear'


def test_independent_same_value_write_does_not_claim_inheritance():
    assert infer([['value_b','value_b','keep'],['value_a','keep','keep']],[0,0])[0]=='s0002'
    assert infer([['value_b','keep','keep'],['value_a','keep','keep']],[0,0])[0]=='s0001'
