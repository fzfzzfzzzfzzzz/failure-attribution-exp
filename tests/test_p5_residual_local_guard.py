import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p5_residual_local_guard import local_view


STATE=('Task:\nCheck the supplied original input.\n\nObserved excerpts in execution order:\n'
       's0001 | Agent Planner\nKeep this exact  two-space phrase.\n\n'
       's0002 | Agent Worker\nCopy the earlier operation.\n\n'
       's0003 | Agent Reporter\nUnrelated later paragraph.\n\n'
       'Inferred producer-to-consumer dependencies. s0001 -> s0002')


def test_local_reader_copies_only_declared_public_spans():
    view,audit=local_view(STATE,'s0001','s0002')
    assert 'Keep this exact  two-space phrase.\n\n' in view
    assert 'Copy the earlier operation.\n\n' in view
    assert 'Unrelated later paragraph' not in view
    assert 'Inferred producer-to-consumer' not in view
    for span in audit['exact_spans']:
        assert STATE[slice(*span['task_span'])] in view
        assert STATE[slice(*span['node_span'])] in view


def test_missing_node_is_not_filled_from_any_external_log():
    with pytest.raises(ValueError):local_view(STATE,'s0001','s0009')
