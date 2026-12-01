import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_evidence_sensitivity import mask,contrast,BOUNDARY,MARKER


def test_mask_preserves_paths_and_other_bodies():
    state='Task: check\n\ns0001 | Agent a\nfirst\n\ns0002 | Agent b\nsecond'+BOUNDARY+'\ns0001 -> s0002: first'
    new,visible=mask(state,['s0001'])
    assert visible==['s0001','s0002']
    assert 'first\n\n' not in new and 'second' in new and MARKER in new
    assert new.partition(BOUNDARY)[2]==state.partition(BOUNDARY)[2]


def test_invisible_node_cannot_be_manufactured():
    with pytest.raises(ValueError,match='absent'):
        mask('s0001 | Agent a\ntext'+BOUNDARY+'\npath',['s0002'])


def test_directional_evidence_accepts_only_expected_signs():
    yes={'a':.7,'b':.3};neutral={'a':.5,'b':.5};strong={'a':.9,'b':.1}
    assert contrast(yes,neutral,neutral,strong,'a','b')['evidence_sensitive']
    assert not contrast(yes,neutral,strong,strong,'a','b')['evidence_sensitive']
    assert not contrast(yes,strong,neutral,strong,'a','b')['evidence_sensitive']


def test_identical_views_abstain():
    same={'a':.8,'b':.2}
    assert not contrast(same,same,same,same,'a','b')['evidence_sensitive']
