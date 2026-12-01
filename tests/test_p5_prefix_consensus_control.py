from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_prefix_consensus_control import consensus


def response(choices,probabilities):
    return dict(valid_output=True,readouts={k:dict(answer=dict(choice=c,probabilities=p))
        for k,c,p in zip(('0','128','512','1024'),choices,probabilities,strict=True)})


def test_high_final_confidence_cannot_override_an_earlier_disagreement():
    r=response(['a','b','b','b'],[{'a':.6,'b':.4}]+[{'a':.01,'b':.99}]*3)
    assert consensus(r,'a')==('a','prefix_disagreement')


def test_early_low_confidence_agreement_needs_final_original_gate():
    r=response(['b']*4,[{'a':.49,'b':.51}]*3+[{'a':.2,'b':.8}])
    assert consensus(r,'a')[0]=='b'
    r['readouts']['1024']['answer']['probabilities']={'a':.49,'b':.51}
    assert consensus(r,'a')[0]=='a'


def test_missing_or_invalid_response_keeps_original_decision():
    assert consensus(None,'a')[0]=='a'
    assert consensus(dict(valid_output=False),'a')[0]=='a'
