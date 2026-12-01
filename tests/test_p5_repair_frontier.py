import sys
from pathlib import Path
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_repair_frontier_control import first_repair,infer


def test_last_persistent_origin_matches_executed_repair_exhaustively():
    for bits in product((0,1),repeat=6):
        history=[bits[t*2:t*2+2] for t in range(3)];origins=[]
        for q in range(2):
            if not history[-1][q]:continue
            at=2
            while at and history[at-1][q]:at-=1
            origins.append(at)
        expected=f's{max(origins)+1:04d}' if origins else 'no_failure'
        assert first_repair(history)==expected


def test_known_terminal_introduction_dominates_unknown_other_faults():
    assert infer([['no','no','yes'],['unclear','unclear','unclear']])[0]=='s0003'
    assert infer([['unclear']*3,['unclear']*3])[0]=='unclear'


def test_same_value_reintroduction_removes_unjustified_certainty():
    values=[['yes']*3,['no']*3]
    assert infer(values)[0]=='s0001'
    assert infer(values,True)[0]=='unclear'
    assert set(infer(values,True)[1]['possible_earliest_repairs'])=={'s0001','s0002','s0003'}
