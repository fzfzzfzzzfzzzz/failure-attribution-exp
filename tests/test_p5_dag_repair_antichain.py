import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_dag_repair_antichain import examples, solve, exhaustive


def resolved(name):
    c=next(c for c in examples() if c['name']==name)
    r=solve(c['nodes'],c['sinks'],c['candidates'])
    assert r['minimal_repairs']==exhaustive(c['nodes'],c['sinks'],c['candidates'])
    return r


def test_nonadjacent_reuse_bypasses_corrected_intermediate():
    r=resolved('old_artifact_reused_after_intermediate_repair')
    assert r['single_step_repairs']==['s1','s4']
    assert r['observed']==dict(s1=True,s2=True,s3=False,s4=True)


def test_identical_edges_and_observations_can_have_different_repairs():
    anybad=resolved('same_topology_any_bad_merge')
    allbad=resolved('same_topology_all_bad_merge')
    assert anybad['observed']==allbad['observed']
    assert anybad['earliest_single_step_repair']=='s3'
    assert allbad['earliest_single_step_repair']=='s1'


def test_multiple_output_failure_is_not_forced_to_one_culprit():
    r=resolved('two_separate_outputs_without_single_repair')
    assert r['status']=='multiple_step_repair_only'
    assert r['single_step_repairs']==[]
    assert len(r['minimal_repairs'])==4
    assert all(len(s)==2 for s in r['minimal_repairs'])


def test_equal_bad_independent_write_breaks_origin():
    assert resolved('independent_same_bad_write')['earliest_single_step_repair']=='s2'


def test_success_and_infeasibility_are_distinct():
    assert resolved('no_failure')['minimal_repairs']==[[]]
    assert resolved('empty_candidate_pool')['minimal_repairs']==[]
    assert resolved('empty_candidate_pool')['status']=='no_candidate_repair'


def test_bad_topology_and_arity_fail_closed():
    with pytest.raises(ValueError):
        solve([dict(id='s1',op='copy',parents=['s1'])],['s1'],['s1'])
    with pytest.raises(ValueError):
        solve([dict(id='s1',op='bad',parents=[]),dict(id='s2',op='any_bad',parents=['s1'])],['s2'],['s1'])
