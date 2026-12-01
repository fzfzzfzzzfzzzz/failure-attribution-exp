import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_fixed_text_components import combine


def test_conflicting_nonbase_proposals_keep_original():
    assert combine('s1','s2','s3')=='s1'
    assert combine('s1','s2','s2')=='s2'
    assert combine('s1','s1','s3')=='s3'
    assert combine('s1','s2','s1')=='s2'
    assert combine('s1','s1','s1')=='s1'
