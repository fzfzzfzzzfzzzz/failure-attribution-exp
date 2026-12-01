import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_goal_preservation import select_goal


def answer(choice,p=.9):
    labels=('direct','subtask','changed','unclear')
    return dict(choice=choice,probabilities={k:p if k==choice else (1-p)/3 for k in labels})


def test_unique_supported_change_is_a_proposal():
    info=dict(sources=['a','b'],missing=[])
    assert select_goal(info,{'a':answer('changed'),'b':answer('subtask')},['a'])=='a'


def test_ambiguity_missing_and_outside_pool_do_not_force_blame():
    info=dict(sources=['a','b'],missing=[])
    assert select_goal(info,{'a':answer('changed'),'b':answer('changed')},['a','b']) is None
    assert select_goal(info,{'a':answer('changed'),'b':answer('unclear')},['a','b']) is None
    assert select_goal(info,{'a':answer('changed'),'b':answer('direct')},['b']) is None
    assert select_goal(dict(sources=['a','b'],missing=['a']),{'b':answer('changed')},['a','b']) is None


def test_low_confidence_does_not_pass():
    assert select_goal(dict(sources=['a'],missing=[]),{'a':answer('changed',.4)},['a']) is None
