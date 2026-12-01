import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_schema_grounding_audit import bindings,occurrences


def test_repeated_field_is_bound_inside_the_selected_requirement():
    task='Input angles are supplied. Render angles in degrees.'
    item=dict(field_quote='angles',requirement_quote='Render angles in degrees',required_value_quote='degrees')
    out=bindings(task,item)
    assert len(out)==1
    start,end=out[0]['requirement_span']
    assert task.index('angles')<start
    assert all(start<=a<b<=end and task[a:b]=='angles' for a,b in out[0]['field_spans'])


def test_duplicate_requirements_remain_ambiguous():
    task='Use x in metres. Again: Use x in metres.'
    out=bindings(task,dict(field_quote='x',requirement_quote='Use x in metres',required_value_quote='metres'))
    assert len(out)==2 and out[0]['requirement_span']!=out[1]['requirement_span']


def test_external_field_or_empty_quote_is_rejected():
    with pytest.raises(ValueError):occurrences('task','')
    with pytest.raises(ValueError):bindings('Use x in metres; y in degrees.',dict(field_quote='y',requirement_quote='Use x in metres',required_value_quote='metres'))
