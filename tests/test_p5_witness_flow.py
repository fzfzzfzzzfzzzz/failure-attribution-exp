import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_witness_flow import infer_sources


def solve(observations,candidates=('a','b','c')):
    return infer_sources(['a','b','c'],[('a','b'),('b','c')],observations,'c',candidates)


def test_corrected_old_error_does_not_erase_distinct_new_error():
    r=solve({'old':{'a':'x','b':'','c':''},'new':{'a':'','b':'y','c':'y'}})
    assert r['unique_candidate']=='b'
    assert set(r['active_witnesses'])=={'new'}


def test_untested_upstream_prevents_first_tested_source_claim():
    r=solve({'probe':{'a':None,'b':'bad','c':'bad'}})
    assert r['unique_candidate'] is None
    assert r['common_sources']==['a','b']


def test_redundant_evidence_is_idempotent():
    x={'a':'','b':'bad','c':'bad'}
    assert solve({'x':x})['common_sources']==solve({'x':x,'duplicate':x})['common_sources']


def test_multiple_independent_origins_do_not_force_single_answer():
    r=solve({'one':{'a':'x','b':'x','c':'x'},'two':{'a':'','b':'y','c':'y'}})
    assert r['common_sources']==[] and r['unique_candidate'] is None


def test_changed_failure_is_not_automatically_new_or_inherited():
    r=solve({'one':{'a':'x','b':'y','c':'y'}})
    assert r['common_sources']==['a','b']


def test_outside_candidate_source_cannot_be_silently_deleted():
    r=solve({'one':{'a':None,'b':'x','c':'x'}},candidates=('b','c'))
    assert r['unique_candidate'] is None


def test_bad_graph_or_implicit_missing_observation_is_rejected():
    with pytest.raises(ValueError):infer_sources(['a','b'],[('b','a')],{},'b',['a','b'])
    with pytest.raises(ValueError):solve({'one':{'b':'bad','c':'bad'}})
