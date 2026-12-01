import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_local_goal import extract,BOUNDARY,PATH


def test_exact_offsets_exclude_other_nodes_and_paths():
    state='Task:\nWhich value?'+BOUNDARY+'\n\ns0001 | Agent a\nGet the value.\n\ns0002 | Agent b\nOther body.'+PATH+'\ns0001 -> s0002: round dispatch'
    task,body,audit=extract(state,'s0001')
    assert task=='Which value?' and body=='Get the value.\n\n'
    assert body==state[slice(*audit['node_span'])]
    assert task==state[slice(*audit['task_span'])]


def test_missing_target_is_not_substituted():
    state='Task:\nTask'+BOUNDARY+'\n\ns0001 | Agent a\nrequest'+PATH+'\npath'
    with pytest.raises(ValueError,match='missing'):
        extract(state,'s0002')
