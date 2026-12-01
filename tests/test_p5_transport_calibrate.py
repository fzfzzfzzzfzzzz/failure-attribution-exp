import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_transport_calibrate import configuration,infer


def example():
    return dict(trace_id='mechanism-only',route='review',base_answer=dict(choice='b',probabilities=dict(a=.15,b=.6,c=.25)),
        observation_mass=1.,nodes=['a','b','c'],observed_nodes=['a','b','c'],pool=['a','b'],
        edges=[dict(source='a',target='b',accepted=True),dict(source='b',target='c',accepted=True)])


def test_zero_propagation_keeps_base_with_observation_outside_source_pool():
    row=example();cfg=configuration()
    for method in cfg['methods']:
        result=infer(row,method,dict(alpha=0,depth=1,beta=4),cfg)
        assert result['selected']=='b'


def test_outer_routing_and_low_visible_mass_cannot_be_overridden():
    row=example();cfg=configuration();setting=dict(alpha=.75,depth=4,beta=0)
    for route in ['protected','no_concrete_challenger']:
        result=infer({**row,'route':route},'typed_inversion',setting,cfg)
        assert result['selected']=='b' and result['reason']==route
    result=infer({**row,'observation_mass':.4},'typed_inversion',setting,cfg)
    assert result['selected']=='b' and result['reason']=='insufficient_visible_probability_mass'
