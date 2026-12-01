from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_arithmetic_witness import check,witnesses


def test_rounding_is_not_called_an_arithmetic_error():
    assert not check('-11.42 / 4.184','-2.73')['violated']
    assert check('-11.42 / 4.184','-3.80')['violated']


def test_literal_arithmetic_and_fraction_are_exact():
    assert check('2 + 3','6')['violated']
    assert not check(r'\frac{1}{2}+\frac{1}{2}','1')['violated']


@pytest.mark.parametrize('left',['2 metres + 3 metres','x+3','__import__("os")','1/0','2**999999'])
def test_unknown_units_variables_and_dangerous_syntax_are_rejected(left):
    with pytest.raises((ValueError,ZeroDivisionError)):check(left,'5')


def test_rejected_math_stays_unclassified_until_polarity_check():
    text=r'The claim \(2+3=6\) is wrong; instead \(2+3=5\).'
    rows,stats=witnesses(text)
    assert len(rows)==1 and rows[0]['quote']==r'\(2+3=6\)'
    assert rows[0]['claim_status'].startswith('unclassified')


def test_chain_skips_variable_but_checks_numeric_part():
    rows,_=witnesses(r'\(x=2\times3=8\)')
    assert len(rows)==1 and rows[0]['left_value']=='6'
