import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_consistent_state_completion import complete,PRIMARY


def answer(choice,classes):
    return dict(choice=choice,probabilities={c:.97 if c==choice else .03/(len(classes)-1) for c in classes})


def test_changed_without_explicit_value_cannot_flip():
    ops=[[answer('keep',['value_a','value_b','keep','unknown']) for _ in range(3)]]
    rel=[[answer('changed',['same','changed','unclear']) for _ in range(2)]]
    states,fills=complete([['no','unclear','yes']],ops,rel,[0],PRIMARY)
    assert states==[['no','unclear','yes']] and not fills


def test_fills_do_not_recursively_become_new_observations():
    ops=[[answer('keep',['value_a','value_b','keep','unknown']) for _ in range(3)]]
    rel=[[answer('same',['same','changed','unclear']) for _ in range(2)]]
    states,fills=complete([['no','unclear','unclear']],ops,rel,[0],PRIMARY)
    assert states==[['no','no','unclear']] and len(fills)==1
