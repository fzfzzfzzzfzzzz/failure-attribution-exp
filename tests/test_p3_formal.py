"""Scientific selection, held-out isolation and GPU ownership regressions."""
import json
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def test_selection_uses_macro_then_micro_then_lower_lr():
    from p3f_score import choose_learning_rate
    # A higher micro score must not replace the predeclared framework macro.
    scores={'1e-05':dict(mean_macro_joint=.5,mean_micro_joint=.4),'2e-05':dict(mean_macro_joint=.4,mean_micro_joint=.9)}
    assert choose_learning_rate(scores,[1e-5,2e-5])==1e-5
    scores['2e-05']['mean_macro_joint']=.5
    assert choose_learning_rate(scores,[1e-5,2e-5])==2e-5
    scores['2e-05']['mean_micro_joint']=.4
    assert choose_learning_rate(scores,[2e-5,1e-5])==1e-5


def test_prepare_never_decodes_unwanted_heldout_label_or_retains_answers(tmp_path,monkeypatch):
    import prepare_p3_pilot as prep
    folder=tmp_path/'data/private_labels';folder.mkdir(parents=True)
    wanted=dict(trace_id='train',gold_agent_ids=['A'],gold_step_ids=['s0001'],reference_answer='PRIVATE',reason='PRIVATE')
    # Would raise JSONDecodeError if the held-out row were decoded.
    (folder/'labels.jsonl').write_text(json.dumps(wanted)+'\n'+ '{"trace_id":"heldout","bad":not-json}\n',encoding='utf-8')
    monkeypatch.setattr(prep,'ROOT',tmp_path)
    assert prep.selected_labels({'train'})=={'train':{k:wanted[k] for k in ['trace_id','gold_agent_ids','gold_step_ids']}}


@pytest.mark.skipif(sys.platform!='linux',reason='process-group monitor is Linux-only')
def test_foreign_gpu_detection_allows_own_probe_group_and_leaves_foreign_pid_identified(monkeypatch):
    import p3f_run as supervisor
    class Child:
        pid=100
        def poll(self):return None
    monkeypatch.setattr(supervisor,'children',[Child()])
    monkeypatch.setattr(supervisor.subprocess,'check_output',lambda *a,**k:'101, GPU-target\n202, GPU-target\n303, GPU-other\n')
    monkeypatch.setattr(supervisor.os,'getpgid',lambda pid:{101:100,202:202}[pid])
    assert supervisor.foreign_gpu_pids('GPU-target')==[202]
