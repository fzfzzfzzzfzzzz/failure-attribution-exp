import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_witness_flow_conservative import infer_sources


def test_equal_finite_results_do_not_prove_same_origin():
    obs={'probe':{'a':None,'b':'bad','c':'bad','d':'bad'}}
    r=infer_sources(['a','b','c','d'],[('a','b'),('b','c'),('c','d')],obs,'d',
                    ['a','b','c'],{'probe':[('c','d')]})
    assert r['common_sources']==['a','b','c']
    assert r['unique_candidate'] is None


def test_specific_verified_contract_can_narrow_ambiguous_probe():
    obs={'probe':{'a':None,'b':'bad','c':'bad'},'exact':{'a':'','b':'new','c':'new'}}
    r=infer_sources(['a','b','c'],[('a','b'),('b','c')],obs,'c', ['a','b','c'],{'probe':[]})
    assert r['active_witnesses']['probe']==['a','b','c']
    assert r['unique_candidate']=='b'
