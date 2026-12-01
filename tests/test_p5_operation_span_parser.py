import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_operation_span_parser import operation_spans,aggregate


def test_mixed_property_actions_remain_verbatim_and_separate():
    body='I kept the reversed traversal and reduced each occurrence to one emission.'
    spans=operation_spans(body)
    assert [s['lexical_kind'] for s in spans]==['inherit','overwrite']
    assert all(body[s['start']:s['end']]==s['text'] for s in spans)
    assert 'reversed traversal' in spans[0]['text']
    assert 'one emission' in spans[1]['text']


def test_independent_write_does_not_treat_negated_copy_as_inheritance():
    spans=operation_spans('I constructed a new rule. It does not inherit any previous setting.')
    assert len(spans)==1 and spans[0]['lexical_kind']=='overwrite'


def test_unobserved_transform_has_no_invented_action():
    assert operation_spans('I ran an external transformation. Its implementation and output are not included.')==[]


def test_one_assignment_can_govern_two_coordinated_properties():
    body='I set missing scores last and equal-score record_id ordering to increasing.'
    spans=operation_spans(body)
    assert len(spans)==1 and spans[0]['text']==body and spans[0]['lexical_kind']=='overwrite'


def test_aggregate_probability_tracks_semantic_class_without_claiming_calibration():
    spans=[dict(lexical_kind='inherit'),dict(lexical_kind='inherit'),dict(lexical_kind='overwrite')]
    answer=dict(choice='unestablished',probabilities=dict(p00=.2,p01=.2,p02=.25,unestablished=.35))
    actual=aggregate(answer,spans)
    assert actual['choice']=='inherit' and actual['probabilities']['inherit']==.4
    assert actual['selected_span_class']=='unknown'
