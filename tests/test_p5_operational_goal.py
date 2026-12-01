import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_operational_goal import event,guarded


def answer(p):
    return dict(choice=max(p,key=p.get),probabilities=p)


def test_operational_decision_is_invariant_to_valid_class_split():
    a=answer(dict(direct=.25,subtask=.4,changed=.25,unclear=.1))
    b=answer(dict(direct=.6,subtask=.05,changed=.25,unclear=.1))
    assert event(a)['choice']==event(b)['choice']=='valid'
    assert abs(event(a)['probabilities']['valid']-event(b)['probabilities']['valid'])<1e-12


def test_native_abstention_does_not_fabricate_a_probability_vector():
    n=answer(dict(direct=.1,subtask=.1,changed=.1,unclear=.7))
    q=answer(dict(direct=.01,subtask=.01,changed=.97,unclear=.01))
    out=guarded(n,q)
    assert out['choice']=='unclear' and out['native_unclear_veto']
    assert out['probabilities']==event(q)['probabilities']
    assert q['probabilities']['changed']==.97


def test_clear_native_does_not_override_qwen_operational_discrimination():
    n=answer(dict(direct=.8,subtask=.1,changed=.05,unclear=.05))
    q=answer(dict(direct=.1,subtask=.1,changed=.7,unclear=.1))
    out=guarded(n,q)
    assert out['choice']=='changed' and not out['native_unclear_veto']
