import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_operation_frame_control import frame_kind


def test_leave_object_in_state_is_not_new_exclusion():
    kind,audit=frame_kind(dict(text='left inactive item Z excluded: Q,',lexical_kind='overwrite'))
    assert kind=='inherit' and audit


def test_new_independent_rule_definition_dominates_its_data_retention_behavior():
    text='I defined a new selector with repeated values retained. These rules are independently specified.'
    assert frame_kind(dict(text=text,lexical_kind='inherit'))[0]=='overwrite'


def test_conflicting_prior_reuse_prevents_independence_certificate():
    text='I defined a new selector but retained the previous cutoff. These rules are independently specified.'
    assert frame_kind(dict(text=text,lexical_kind='inherit'))[0]=='unknown'


def test_unmatched_text_does_not_get_an_invented_frame():
    assert frame_kind(dict(text='I restored sorting order.',lexical_kind='overwrite'))==('overwrite',[])
    assert frame_kind(dict(text='I left the room and excluded a row.',lexical_kind='overwrite'))==('overwrite',[])
