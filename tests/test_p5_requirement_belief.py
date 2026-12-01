from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from p5_requirement_belief import compatible_sources, belief_source


def answer(value):
    return {'choice': value, 'probabilities': {v: float(v == value) for v in ('yes', 'no', 'unclear')}}


def test_identity_and_recurrence_remain_distinct():
    assert compatible_sources(('yes','yes','yes','no','yes','no')) == ('s0001',)
    assert compatible_sources(('yes','yes','no','no','yes','yes')) == ('s0002',)
    assert compatible_sources(('yes','no','yes','no','no','no')) == ('s0003',)
    assert set(compatible_sources(('yes','yes','unclear','no','yes','unclear'))) == {'s0001','s0002','unclear'}


def test_irrelevant_old_requirement_uncertainty_is_marginalized():
    matrix = {'c1': list(map(answer, ['yes','yes','yes'])),
              'c2': list(map(answer, ['unclear','unclear','no']))}
    chosen, audit = belief_source(matrix)
    assert chosen == 's0001'
    assert audit['belief']['s0001'] == 1


def test_earlier_unknown_does_not_become_no():
    matrix = {'c1': list(map(answer, ['unclear','yes','yes'])),
              'c2': list(map(answer, ['no','yes','no']))}
    chosen, audit = belief_source(matrix)
    assert chosen == 'unclear'
    assert audit['belief']['s0001'] == audit['belief']['s0002'] == 0
    assert audit['plausibility']['s0001'] == audit['plausibility']['s0002'] == 1


def test_probabilistic_mass_is_normalized_without_unknown_half_split():
    a = {'probabilities': {'yes': .7, 'no': .2, 'unclear': .1}}
    _, audit = belief_source({'c1': [a] * 3, 'c2': [a] * 3})
    assert abs(audit['mass_sum'] - 1) < 1e-10
    assert sum(audit['belief'].values()) < 1
    assert all(audit['belief'][s] <= audit['plausibility'][s] for s in audit['belief'])
