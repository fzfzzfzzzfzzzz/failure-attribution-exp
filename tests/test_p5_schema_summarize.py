import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_schema_summarize_v2 import merge_case


def test_identity_is_merged_once_without_losing_response():
    case=dict(trace_id='x',population='train',task='Task text',uses=[],task_sha256='task-hash')
    raw=dict(trace_id='x',response=dict(raw_text='[]'),latency_ms=1.)
    row=merge_case(case,raw)
    assert row['response']==raw['response'] and row['task']==case['task']
    assert row['trace_id']=='x' and row['latency_ms']==1.
    with pytest.raises(ValueError):merge_case(case,{**raw,'trace_id':'y'})
