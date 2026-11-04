import json
from pathlib import Path
import subprocess
import sys
import pytest
from fa_exp.data.ingest import from_ww,pro_public
from fa_exp.prompts.build import build_request
from fa_exp.worker import validate_config


def test_original_answers_reasons_and_labels_excluded(encoder):
    row=dict(question="Copy 2",history=[dict(role="Planner",content="copy 2",ground_truth="SECRET_HISTORY")],
             ground_truth="SECRET_REFERENCE",mistake_agent="SECRET_AGENT",mistake_step="SECRET_STEP",mistake_reason="SECRET_REASON")
    t,_,_=from_ww(row,"handcrafted","unit.json")
    t["ground_truth"]="SECRET_CANONICAL";t["extras"]={"hidden":"SECRET_EXTRAS"}
    request,_=build_request(t,encoder,{})
    text=json.dumps(request)
    assert "SECRET_" not in text and "ground_truth" not in text


def test_pro_json_strings_and_nested_tool_whitelist(encoder):
    row=dict(id="syn",framework="magentic-one",benchmark="unit",task=json.dumps(dict(query="Copy 2",answer="SECRET_ANSWER",reference_answer="SECRET_REF")),
             ground_truth=json.dumps(dict(step="SECRET_STEP")),extras=json.dumps(dict(agents="SECRET_EXTRAS")),
             trajectory=json.dumps([dict(kind="agent",agent="Planner",round=0,position=0,output="copy 2",phase=["SECRET_PHASE"],
                 tool_actions=[dict(code_block="print(2)",ground_truth="SECRET_TOOL",annotator_reason="SECRET_REASON")])]))
    trace,_=pro_public(row);request,_=build_request(trace,encoder,{})
    s=json.dumps(request)
    assert "SECRET_" not in s
    assert "print(2)" in s and "ground_truth" not in s


@pytest.mark.parametrize("key",["labels_path","private_labels","raw_dataset","reference_answer"])
def test_label_path_config_rejected(key):
    with pytest.raises(ValueError,match="private paths"):
        validate_config({"method":"kev_choice_zs",key:"data/private_labels/labels.jsonl"})


def test_inference_audit_guard_denies_actual_file_read(tmp_path):
    private=tmp_path/"data/private_labels";private.mkdir(parents=True)
    (private/"labels.jsonl").write_text("SECRET",encoding="utf-8")
    code="from fa_exp.security import install_audit_guard; from pathlib import Path; import sys; install_audit_guard(sys.argv[1]); Path(sys.argv[1], 'data/private_labels/labels.jsonl').read_text()"
    result=subprocess.run([sys.executable,"-c",code,str(tmp_path)],capture_output=True,text=True)
    assert result.returncode!=0
    assert "PermissionError" in result.stderr and "SECRET" not in result.stdout


def test_linux_landlock_denies_native_read(tmp_path):
    if not sys.platform.startswith("linux"):pytest.skip("kernel enforcement is tested in WSL")
    import ctypes
    if ctypes.CDLL(None,use_errno=True).syscall(444,0,0,1)<1:
        pytest.skip("optional Landlock is unavailable; mandatory Python file-read denial test still runs")
    denied=tmp_path/"private.txt";denied.write_text("SECRET")
    code="""from fa_exp.security import landlock_read_allowlist,system_read_paths
import ctypes,os,sys
landlock_read_allowlist(system_read_paths(),required=True)
libc=ctypes.CDLL(None,use_errno=True)
fd=libc.open(sys.argv[1].encode(),0)
assert fd == -1 and ctypes.get_errno()==13,(fd,ctypes.get_errno())
print('native read denied')
"""
    result=subprocess.run([sys.executable,"-c",code,str(denied)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
