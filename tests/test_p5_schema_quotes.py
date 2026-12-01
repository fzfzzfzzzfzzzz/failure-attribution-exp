import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_schema_quotes import parse


def test_exact_quotes_have_auditable_offsets():
    task='Use angles in degrees.'
    result=parse(json.dumps([dict(field_quote='angles',requirement_quote='angles in degrees',required_value_quote='degrees')]),task)
    assert len(result['accepted'])==1
    assert all(task[s:e]==result['accepted'][0][k] for k,(s,e) in result['accepted'][0]['task_spans'].items())


def test_invented_value_or_disconnected_field_is_rejected():
    task='Use angles in degrees and coordinates in x-y order.'
    invented=dict(field_quote='angles',requirement_quote='angles in radians',required_value_quote='radians')
    wrong_binding=dict(field_quote='angles',requirement_quote='coordinates in x-y order',required_value_quote='x-y order')
    result=parse(json.dumps([invented,wrong_binding]),task)
    assert not result['accepted'] and len(result['rejected'])==2


def test_invalid_structure_is_not_silently_repaired():
    assert not parse('I think the answer is []','Task')['json_valid']
    assert not parse('{}','Task')['json_valid']
    assert parse('[]','Task')['accepted']==[]
