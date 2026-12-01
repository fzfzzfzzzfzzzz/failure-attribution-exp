import copy
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_native_pairing import ARMS,pack,validate_answers,arm_order
from p2_common import body_hash


def test_all_questions_are_validated_not_only_first():
    q=dict(type='choice',instructions='Which?',criteria={'a':'A','b':'B'})
    request=dict(questions={'first':q,'second':q})
    good=dict(type='choice',choice='a',probabilities={'a':.6,'b':.4})
    response=dict(answers={'first':good,'second':copy.deepcopy(good)})
    validate_answers(request,response)
    response['answers']['second']['probabilities']['b']=float('nan')
    with pytest.raises(ValueError):validate_answers(request,response)
    response['answers'].pop('second')
    with pytest.raises(ValueError):validate_answers(request,response)


def test_packing_rejects_changed_state_duplicate_questions_and_budget():
    class Encoder:
        def count_request(self,r):return len(r['questions'])*10
    def case(name,state,qid):
        r=dict(model='kev-4b',state=state,questions={qid:dict(type='choice',instructions='Choose',criteria={'a':'First','b':'Second'})})
        return dict(trace_id=name,request=r,request_sha256=body_hash(r))
    a=case('a','same','value');b=case('b','same','operation')
    merged=pack([a,b],Encoder(),20)
    assert merged['request']['questions']=={**a['request']['questions'],**b['request']['questions']}
    with pytest.raises(ValueError):pack([a,case('c','different','operation')],Encoder(),30)
    with pytest.raises(ValueError):pack([a,case('c','same','value')],Encoder(),30)
    with pytest.raises(ValueError):pack([a,b],Encoder(),19)


def test_balanced_order_covers_positions_and_direct_carryover():
    orders=[arm_order(i) for i in range(4)]
    assert all({r[i] for r in orders}==set(ARMS) for i in range(4))
    adjacent=[(r[i],r[i+1]) for r in orders for i in range(3)]
    assert set(adjacent)=={(a,b) for a in ARMS for b in ARMS if a!=b}
