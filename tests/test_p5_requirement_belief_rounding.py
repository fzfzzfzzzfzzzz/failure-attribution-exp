from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_requirement_belief_v2 import belief_source


def test_native_rounding_is_normalized_without_new_confidence_parameters():
    a={'probabilities':{'yes':.3333,'no':.3333,'unclear':.3333}}
    b={'probabilities':{'yes':.6000,'no':.3001,'unclear':.1000}}
    _,audit=belief_source({'c1':[a,b,a],'c2':[b,a,b]})
    assert abs(audit['mass_sum']-1)<1e-10
    assert a['probabilities']['yes']==.3333


def test_non_rounding_probability_errors_are_still_rejected():
    a={'probabilities':{'yes':.8,'no':.3,'unclear':.1}}
    with pytest.raises(ValueError,match='invalid local scores'):
        belief_source({'c1':[a]*3,'c2':[a]*3})
