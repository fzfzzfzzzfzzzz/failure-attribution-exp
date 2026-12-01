import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_selective_fact_queries import replay,PRIMARY

PRIOR={'s0001':.7,'s0002':.2,'s0003':.1,'unclear':0.}


def test_terminal_good_can_stop_without_any_operations():
    r=replay([['yes','yes','no']],[['overwrite','overwrite']],PRIOR,PRIMARY,'test')
    assert r['choice']=='unclear' and r['roots']==['no_failure']
    assert len(r['queries'])==1 and r['queries'][0]['step_id']=='s0003'


def test_last_bad_write_needs_no_intermediate_value_calls():
    r=replay([['yes']*3],[['inherit','overwrite']],PRIOR,PRIMARY,'test')
    assert r['choice']=='s0003' and len(r['queries'])==2


def test_unknown_terminal_prevents_fabricated_failure():
    r=replay([['yes','yes','unclear']],[['inherit','unknown']],PRIOR,PRIMARY,'test')
    assert r['choice']=='unclear' and 'no_failure' in r['roots']
    assert len({(q['kind'],q['property'],q['step_id']) for q in r['queries']})==len(r['queries'])
