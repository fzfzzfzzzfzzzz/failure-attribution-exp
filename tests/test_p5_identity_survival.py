from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_identity_survival import semantic_labels,source_from_answers,symbolic_history


def answer(choice):
    return dict(choice=choice,probabilities={k:.98 if k==choice else .01 for k in ('yes','no','unclear')})


def test_repair_of_one_error_does_not_erase_another_identity():
    assert symbolic_history('old')==[1,3,1]
    assert symbolic_history('new')==[1,3,2]
    for variant in ('old','new'):
        labels=semantic_labels(variant)
        predicted,used=source_from_answers(*(answer(labels['presence'][n]) for n in ('s0001','s0002')))
        assert predicted==labels['source']


def test_recurrence_has_later_source_and_stops_after_repair_check():
    labels=semantic_labels('recur')
    assert labels['presence']=={'s0001':'yes','s0002':'no'}
    assert source_from_answers(answer('yes'),answer('no'))==('s0003',['s0002'])


def test_missing_final_state_or_uncertain_observation_does_not_force_source():
    assert semantic_labels('unknown')['source']=='unclear'
    uncertain=dict(choice='yes',probabilities={'yes':.5,'no':.3,'unclear':.2})
    assert source_from_answers(answer('yes'),uncertain)[0]=='unclear'
    assert source_from_answers(answer('yes'),answer('unclear'))[0]=='unclear'
