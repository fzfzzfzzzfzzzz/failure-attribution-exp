import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_visible_closure import closure


def state(rows):
    return 'Task:\nFind a fact.\n\nObserved excerpts in execution order:\n\n'+''.join(f'{s} | Agent {a}\n{b}\n\n' for s,a,b in rows)+'\n\nInferred producer-to-consumer dependencies.\n'


def test_explicit_consecutive_receiver_is_recovered_without_modifying_state():
    text=state([('s0001','orchestrator','WebSurfer, please search for the fact.'),('s0002','websurfer','Observed result')])
    old=text;evidence,w=closure(text,[])
    assert text==old and len(evidence)==1 and evidence[0]['accepted']
    assert (evidence[0]['source'],evidence[0]['target'])==('s0001','s0002')
    assert w[0]['source_span_audit']['original_state_sha256']==w[0]['target_span_audit']['original_state_sha256']


def test_hidden_gap_or_quoted_request_is_not_a_handoff():
    assert not closure(state([('s0001','orchestrator','WebSurfer, please search.'),('s0003','websurfer','Result')]),[])[0]
    assert not closure(state([('s0001','orchestrator','The old message was: WebSurfer, please search.'),('s0002','websurfer','Result')]),[])[0]


def test_exact_final_answer_requires_same_content():
    rows=[('s0001','coder','FINAL ANSWER: Alpha'),('s0002','orchestrator','FINAL ANSWER: Alpha')]
    assert len(closure(state(rows),[])[0])==1
    rows[1]=('s0002','orchestrator','FINAL ANSWER: Beta')
    assert not closure(state(rows),[])[0]


def test_existing_edge_is_not_double_counted_or_mutated():
    edge=dict(source='s0001',target='s0002',reasons=['phrase reuse'],accepted=False)
    rows=[('s0001','coder','FINAL ANSWER: Alpha'),('s0002','orchestrator','FINAL ANSWER: Alpha')]
    result,_=closure(state(rows),[edge])
    assert len(result)==1 and result[0]['accepted'] and not edge['accepted']
