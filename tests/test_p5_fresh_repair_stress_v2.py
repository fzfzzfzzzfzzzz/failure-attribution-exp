import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_fresh_repair_stress_v2 import authored_labels, operations, run_symbolic
from p5_repair_frontier_control import infer


def test_same_observed_values_can_hide_distinct_repair_sources():
    old=authored_labels('old');reset=authored_labels('independent')
    assert old['history']==reset['history']
    assert old['source']=='s0001'
    assert reset['source']=='s0003'
    # The persistent-copy inference must retain this falsifying example.
    values=[[('yes' if row[q] else 'no') for row in reset['history']] for q in range(2)]
    assert infer(values)[0]=='s0001'
    assert set(infer(values,True)[1]['possible_earliest_repairs'])=={'s0001','s0002','s0003'}


def test_missing_output_and_observed_success_are_distinct_uncertainty_controls():
    missing=authored_labels('unknown');success=authored_labels('no_failure')
    assert missing['source']==success['source']=='unclear'
    assert missing['history'][-1] is None
    assert success['history'][-1]==[0,0]
    assert missing['presence']['c1'][-1]=='unclear'
    assert success['presence']['c1'][-1]=='no'


def test_repair_interventions_reexecute_explicit_operations():
    assert [authored_labels(v)['source'] for v in ('old','new','recur')]==['s0001','s0002','s0003']
    assert run_symbolic(operations('independent'),0)[-1]==[1,0]
    assert run_symbolic(operations('independent'),2)[-1]==[0,0]
