import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_fact_retraction_audit import matrices,retractions


def test_retraction_is_ignorance_not_asserted_opposite():
    queries=[dict(kind='value',property='c1',step_id='s0002',answer='yes'),
             dict(kind='operation',property='c1',step_id='s0002',answer='overwrite')]
    vv,oo=matrices(1,2,queries)
    r=retractions(vv,oo,queries,dict(s0001=.9,s0002=.1))
    assert r['roots']==['s0002']
    assert set(r['retractions'][0]['roots'])=={'no_failure','s0002'}
    assert set(r['retractions'][1]['roots'])=={'s0001','s0002'}
    assert vv==[['unclear','yes']] and oo==[['overwrite']]


def test_unknown_queries_are_not_treated_as_accepted_evidence():
    queries=[dict(kind='value',property='c1',step_id='s0001',answer='unclear')]
    vv,oo=matrices(1,1,queries);r=retractions(vv,oo,queries,dict(s0001=1.))
    assert r['accepted_facts']==0 and r['invariant_choice']=='unclear'
