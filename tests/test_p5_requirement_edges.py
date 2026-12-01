import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_requirement_edge_control_v2 import constrained_source


def answer(value,labels):
    return dict(choice=value,probabilities={k:float(k==value) for k in labels})


def states(one,two):
    return {q:[answer(v,('yes','no','unclear')) for v in vv] for q,vv in zip(('c1','c2'),(one,two))}


def relations(one,two):
    return {q:[answer(v,('same','changed','unclear')) for v in vv] for q,vv in zip(('c1','c2'),(one,two))}


def test_same_edge_resolves_unknown_without_different_forcing_flip():
    m=states(['unclear','yes','yes'],['no','no','no'])
    assert constrained_source(m,relations(['same','same'],['same','same']))[0]=='s0001'
    assert constrained_source(m,relations(['changed','same'],['same','same']))[0]=='unclear'


def test_conflicting_same_abstains_and_repair_starts_new_episode():
    m=states(['yes','no','yes'],['no','no','no'])
    a=constrained_source(m,relations(['same','same'],['same','same']))
    assert a[0]=='unclear' and a[1]['compatible_worlds']==0
    assert constrained_source(m,relations(['changed','changed'],['same','same']))[0]=='s0003'


def test_other_requirement_cannot_repair_target_or_invent_terminal_fact():
    m=states(['yes','yes','unclear'],['no','yes','no'])
    assert constrained_source(m,relations(['same','unclear'],['changed','changed']))[0]=='unclear'
