from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_arithmetic_witness_v2 import check,witnesses


def test_scientific_notation_rounding_is_supported():
    assert not check(r'1.849\times10^{-11}-7.757\times10^{-12}',r'1.073\times10^{-11}')['violated']


def test_plain_bullets_and_chemical_ascii_are_not_math_claims():
    rows,_=witnesses(' - 6 + 4 = 10\n```\n1 = 2\n/    \\\n5     3\n```')
    assert rows==[]


def test_incomplete_math_delimiters_are_not_completed_by_guessing():
    assert witnesses(r'- \( -6 \cdot \frac{5}{4} = -7')[0]==[]


def test_implicit_integer_division_is_ambiguous():
    with pytest.raises(ValueError,match='implicit rounding'):
        check('10/8','1')


def test_large_integer_multiplication_error_survives_conservative_policy():
    assert check('1764 * 6561','11568404')['violated']


def test_input_rounding_is_propagated_as_well_as_output_rounding():
    assert not check('1.91*18.8865','36.0812')['violated']
    assert check('0.08206*300.15','24.638')['violated']


def test_singular_interval_is_abstention():
    rows,counts=witnesses(r'\(1/0.00=100\)')
    assert rows==[] and counts['unsupported_pairs']==1
    with pytest.raises(ValueError,match='zero divisor'):
        check('1/(0.0011 - 0.001)','100')
