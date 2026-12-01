import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_prefix_readout import closed_prefix


def test_forced_prefix_keeps_only_declared_tokens_and_closes():
    assert closed_prefix([1],[2,3,4],2,9,8,[7,9,6],[6])==([1,2,3,7,9,6],dict(ending='forced',thought_tokens=2))


def test_natural_completion_not_duplicated_or_extended():
    a=closed_prefix([1],[2,9,4],3,9,8,[7,9,6],[6])
    b=closed_prefix([1],[2,9,4],10,9,8,[7,9,6],[6])
    assert a==b==([1,2,9,6],dict(ending='natural',thought_tokens=2))


def test_zero_prefix_contains_no_thought_and_eos_is_not_reused():
    assert closed_prefix([1],[2,3],0,9,8,[7,9,6],[6])[0]==[1,7,9,6]
    assert closed_prefix([1],[2,8],2,9,8,[7,9,6],[6])[0]==[1,2,7,9,6]
