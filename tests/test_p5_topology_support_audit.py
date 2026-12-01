from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_topology_support_audit import shape


def test_duplicates_do_not_create_false_join_and_isolates_remain():
    result=shape(['s0001','s0002','s0003'],[('s0001','s0002'),('s0001','s0002')])
    assert result['edges']==1 and result['chain_forest'] and not result['single_path']
    assert result['isolated']==['s0003'] and result['joins']==[]


def test_fork_join_and_cycle_are_separated():
    nodes=['s0001','s0002','s0003','s0004']
    edges=[('s0001','s0002'),('s0001','s0003'),('s0002','s0004'),('s0003','s0004')]
    result=shape(nodes,edges)
    assert result['joins']==['s0004'] and result['forks']==['s0001'] and result['acyclic']
    assert not result['chain_forest']
    assert not shape(nodes,edges+[('s0004','s0001')])['acyclic']
