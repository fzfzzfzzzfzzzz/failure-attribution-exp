import importlib.util
from pathlib import Path
import pytest
from fa_exp.data.ingest import from_ww,pro_public,pro_label


@pytest.mark.parametrize("fault",range(5))
def test_five_synthetic_zero_based(fault):
    row=dict(question="Synthetic copy task",history=[dict(role=f"A{i%2}",content=str(i)) for i in range(5)],
             mistake_step=str(fault),mistake_agent=f"A{fault%2}")
    trace,mapping,label=from_ww(row,"handcrafted","unit.json")
    assert label["gold_step_ids"]==[f"s{fault+1:04d}"]
    assert mapping[fault]["message_index"]==fault
    assert trace["steps"][fault]["agent_id"]==label["gold_agent_ids"][0]


def official():
    p=Path("vendor/whowhen_pro/whowhen_eval/score.py")
    spec=importlib.util.spec_from_file_location("pro_scoring",p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.score


def test_pro_one_based_action_number():
    row=dict(id="synthetic-pro",framework="alfagent",benchmark="unit",task={"query":"Copy 2"},extras={},
             trajectory=[dict(kind="user",content="Copy 2"),dict(kind="action",step_number=1,action="copy 3")],
             ground_truth=dict(agent=None,step=1))
    trace,mapping=pro_public(row);label=pro_label(row,mapping,official())
    assert mapping[0]["benchmark_step"]=="1"
    assert label["gold_step_ids"]==["s0001"]
    assert trace["skip_reason"]=="single_agent_auxiliary"


def test_debate_round_labels_preserved_as_sets():
    row=dict(id="syn-debate",framework="debate",benchmark="unit",task={"query":"test"},extras={},
             trajectory=[dict(kind="round",round=0,turns=[dict(agent_id="a",output="x"),dict(agent_id="b",output="y")])],
             ground_truth=dict(agents=["a"],round=0))
    trace,mapping=pro_public(row);label=pro_label(row,mapping,official())
    assert label["gold_step_ids"]==["s0001","s0002"]
    assert label["gold_agent_ids"]==["a"]
    assert label["evaluation_granularity"]=="round"


def test_dylan_noncontiguous_position():
    row=dict(id="syn-dylan",framework="dylan",benchmark="unit",task={"query":"test"},trajectory=[
        dict(kind="round",round=2,turns=[dict(agent_id="a",position=0,output="x"),dict(agent_id="b",position=3,output="y")])])
    _,mapping=pro_public(row)
    assert [m["benchmark_step"] for m in mapping]==["2.0","2.3"]


def test_mathchat_tool_executor_is_not_a_second_acting_agent():
    row=dict(id="syn-mathchat",framework="mathchat",benchmark="unit",task={"query":"test"},trajectory=[
        dict(agent_id="assistant",round=0,position=1,output="code"),
        dict(agent_id="user_proxy",round=1,position=0,output="tool result")])
    trace,_=pro_public(row)
    assert trace["metadata_public"]["observed_actor_ids"]==2
    assert trace["metadata_public"]["num_agents"]==1
    assert trace["skip_reason"]=="single_agent_auxiliary"
