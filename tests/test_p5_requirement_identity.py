from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_requirement_identity import possible_sources,source_from_matrix


def answer(value):
    return dict(choice=value,probabilities={k:.98 if k==value else .01 for k in ('yes','no','unclear')})


def test_unknown_preserves_all_possible_episode_boundaries():
    assert possible_sources(['unclear','yes','yes'])==['s0001','s0002']
    assert possible_sources(['yes','no','yes'])==['s0003']


def test_other_error_repaired_does_not_move_surviving_identity_origin():
    matrix={'c1':list(map(answer,['yes','yes','yes'])),'c2':list(map(answer,['no','yes','no']))}
    assert source_from_matrix(matrix)[0]=='s0001'
    matrix['c1'][-1]=answer('no');matrix['c2'][-1]=answer('yes')
    assert source_from_matrix(matrix)[0]=='s0002'


def test_missing_final_identity_is_not_inferred_from_upstream_errors():
    matrix={'c1':list(map(answer,['yes','yes','unclear'])),'c2':list(map(answer,['no','yes','unclear']))}
    assert source_from_matrix(matrix)[0]=='unclear'
