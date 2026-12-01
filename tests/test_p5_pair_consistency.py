import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_pair_consistency import winners


def pair(a, b, first, second=None):
    if second is None:
        second = first
    return [{a:first, b:1-first}, {a:second, b:1-second}]


def test_unique_stable_winner():
    result=winners(['a','b','c'], {('a','b'):pair('a','b',.8),
                                  ('a','c'):pair('a','c',.7),
                                  ('b','c'):pair('b','c',.6)})
    assert result['robust_condorcet']=='a'
    assert not result['cycles']


def test_cycle_abstains_even_when_each_edge_is_confident():
    result=winners(['a','b','c'], {('a','b'):pair('a','b',.8),
                                  ('a','c'):pair('a','c',.2),
                                  ('b','c'):pair('b','c',.8)})
    assert result['robust_condorcet'] is None
    assert result['mean_condorcet'] is None
    assert result['cycles']==[['a','b','c']]


def test_option_order_ambiguity_blocks_averaged_win():
    result=winners(['a','b'], {('a','b'):pair('a','b',.9,.4)})
    assert result['mean_condorcet']=='a'
    assert result['robust_condorcet'] is None
    assert result['order_flips']==1


def test_missing_comparison_cannot_be_treated_as_win():
    with pytest.raises(ValueError, match='missing or extra'):
        winners(['a','b','c'], {('a','b'):pair('a','b',.9)})


def test_binary_margin_threshold():
    assert winners(['a','b'], {('a','b'):pair('a','b',.575)})['robust_condorcet']=='a'
    assert winners(['a','b'], {('a','b'):pair('a','b',.5749)})['robust_condorcet'] is None
