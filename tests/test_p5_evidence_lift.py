import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_evidence_lift import lift_choice


def test_multiple_quantized_zero_denominators_do_not_force_winner():
    r=lift_choice('a',{'a':.2,'b':.8},{'a':0,'b':0})
    assert r['selected']=='a'
    assert r['unbounded_denominator_candidates']==['a','b']


def test_one_zero_can_still_have_a_rigorously_large_lower_bound():
    r=lift_choice('a',{'a':.2,'b':.8},{'a':.1,'b':0})
    assert r['selected']=='b'
    assert r['normalized_intervals']['b']['lower']>.99


def test_clear_lift_can_select_nonbase():
    r=lift_choice('a',{'a':.2,'b':.8},{'a':.2,'b':.1})
    assert r['selected']=='b'
    assert r['conservative_margin']>.15


def test_self_body_must_increase_winner_support():
    r=lift_choice('a',{'a':.05,'b':.95},{'a':.5,'b':.96})
    assert r['winner']=='b'
    assert not r['own_evidence_positive']
    assert r['selected']=='a'
