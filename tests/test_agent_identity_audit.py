import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location("agent_identity_audit",Path("scripts/audit_agent_identity.py"))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_public_thought_role_is_same_actor():
    assert module.canonical_actor("Orchestrator (thought)")=="Orchestrator"


def test_routing_label_maps_sender_never_recipient():
    assert module.canonical_actor("Orchestrator (-> WebSurfer)")=="Orchestrator"
    assert module.canonical_actor("Orchestrator (-> WebSurfer)")!="WebSurfer"


def test_unrelated_actor_names_are_not_merged():
    for actor in ["WebSurfer","FileSurfer","Assistant","Computer_terminal","Orchestrator (unknown)"]:
        assert module.canonical_actor(actor)==actor


def test_equal_step_and_joint_share_bootstrap_samples():
    rows=[dict(agent_correct=True,step_correct=True,joint_correct=True),dict(agent_correct=True,step_correct=False,joint_correct=False)]
    ci=module.bootstrap_shared_indices(rows)
    assert ci['step']==ci['joint']
