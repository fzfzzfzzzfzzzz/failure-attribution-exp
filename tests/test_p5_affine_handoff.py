from fractions import Fraction
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_affine_handoff import affine,base_bindings,exact_value,add


def test_unit_normalization_preserves_missing_elapsed_time():
    env=base_bindings();env['T2']={'T':Fraction(2)};env['P2']={'P':Fraction(2)}
    correct=affine('(A-P-T)/2',env)
    copied=affine('((2*A-P2)/2)/2',env)
    assert add(copied,correct,-1)=={'T':Fraction(1,2)}


def test_integer_rounding_not_silently_treated_as_exact():
    with pytest.raises(ValueError,match='inexact'):
        exact_value('(A-P)/2',dict(A=4,P=1))
    assert exact_value('(A-P)/2',dict(A=10,P=2))==4


@pytest.mark.parametrize('expression',['P*T','P/T','helper(P)','P[0]','__import__("os")'])
def test_unsupported_expressions_are_rejected(expression):
    with pytest.raises(ValueError):affine(expression,base_bindings())


def test_algebraic_equivalence_after_unit_conversion():
    env=base_bindings()
    assert affine('(2*A-2*P-2*T)/4',env)==affine('(A-(P+T))/2',env)
