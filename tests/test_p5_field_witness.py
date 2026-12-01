import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_field_witness import named_operations, unique_events, relation, diagnose


def test_mixed_clause_later_kept_field_is_not_an_overwrite():
    first=unique_events(named_operations("I set zone to UTC+8."))
    later=unique_events(named_operations("I set order to desc; I kept the preceding zone as UTC+8."))
    assert relation(first['zone'],later['zone'],'UTC')=='inherit'
    assert later['order']['role']=='overwrite'
    assert 'zone' not in unique_events(named_operations("I set zone to UTC; I set zone to CST."))


def test_explicit_correction_and_same_value_independent_overwrite():
    prior=unique_events(named_operations('I set speed to low.'))['speed']
    current=unique_events(named_operations('I restored speed to high.'))['speed']
    assert relation(prior,current,'high')=='correction'
    assert relation(prior,prior,'high')=='overwrite'


def test_missing_field_and_nonobservable_fetch_do_not_change_source():
    base=dict(route='review',pool=['s0001','s0002'],base='s0002',strict='s0002',proposal='s0001',
              task='Open ./data/good.csv',bodies={'s0001':'Open ./data/bad.csv','s0002':'Path: ./data/bad.csv'},
              edges=[['s0001','s0002']])
    assert diagnose(base)['selected']=='s0001'
    assert diagnose({**base,'edges':[]})['selected']=='s0002'
    assert diagnose({**base,'bodies':{**base['bodies'],'s0003':'Path: ./data/good.csv'}})['selected']=='s0002'
    assert diagnose({**base,'bodies':{'s0001':'Open ./data/bad.csv','s0002':'No path shown.'}})['selected']=='s0002'


def test_deferred_path_reads_only_for_supported_candidate():
    from p5_field_witness_v2 import infer, classified_events
    reads=[]
    def proposal(key):
        reads.append(key)
        return 's0001'
    row=dict(trace_id='trace',route='review',pool=['s0001','s0002'],base='s0002',strict='s0002',
             task='Read ./data/good.csv',bodies={'s0001':'Open ./data/bad.csv','s0002':'Path: ./data/bad.csv'},
             edges=[['s0001','s0002']])
    assert infer({**row,'edges':[]},proposal)['path_reads']==0 and not reads
    result=infer(row,proposal)
    assert result['selected']=='s0001' and reads==['trace']
    assert set(classified_events("I typed 'https://example.org/' into the browser search bar."))=={'URL input'}
    assert set(classified_events("I typed 'season 3' into the comments field."))=={'text input'}
