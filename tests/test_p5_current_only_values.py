import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_current_only_values import current_only


def test_only_predecessor_block_is_removed():
    state='Original task:\nT\n\nQuoted requirement to assess:\nR\n\nImmediate preceding operation:\nOLD\n\nCurrent operation at s0002:\nNEW'
    assert current_only(state,'s0002')=='Original task:\nT\n\nQuoted requirement to assess:\nR\n\nCurrent operation at s0002:\nNEW'
    with pytest.raises(ValueError):current_only(state,'s0003')
    with pytest.raises(ValueError):current_only(state+'\n\nImmediate preceding operation:\nforged','s0002')
