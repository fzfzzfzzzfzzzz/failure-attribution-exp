import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_query_synergy_control import replay
from p5_selective_fact_queries import replay as previous,PRIMARY


def test_complementary_good_properties_do_not_trigger_early_stop():
    values=[['yes']*4,['no','yes','no','no'],['no','no','yes','no']]
    operations=[['inherit']*3,['overwrite','overwrite','inherit'],['inherit','overwrite','overwrite']]
    prior={'s0001':.1,'s0002':.1,'s0003':.7,'s0004':.1,'unclear':0.}
    assert previous(values,operations,prior,PRIMARY,'test')['choice']=='s0003'
    new=replay(values,operations,prior,'source_then_world')
    assert new['choice']=='s0001'
    assert any(q['selection_reason']=='complementary_world' for q in new['queries'])


def test_unknown_answers_exhaust_without_inventing_constraints_or_repeats():
    new=replay([['unclear']*3],[['unknown']*2],{'s0001':.6,'s0002':.3,'s0003':.1,'unclear':0.},'source_then_world')
    assert new['choice']=='unclear' and new['initial_worlds']==new['remaining_worlds']
    assert len(new['queries'])==5
