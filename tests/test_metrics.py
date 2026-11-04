from fa_exp.eval.score import score_pair,summary


def test_agent_right_step_wrong_joint_wrong():
    s=score_pair(dict(valid_output=True,pred_agent_id="Planner",pred_step_id="s0002"),dict(gold_agent_ids=["Planner"],gold_step_ids=["s0001"]))
    assert s==dict(agent_correct=True,step_correct=False,joint_correct=False)


def test_derived_correct_pair_joint_right():
    assert score_pair(dict(valid_output=True,pred_agent_id="Worker",pred_step_id="s0002"),dict(gold_agent_ids=["Worker"],gold_step_ids=["s0002"]))["joint_correct"]


def test_invalid_timeout_remain_in_denominator():
    label=dict(gold_agent_ids=["Worker"],gold_step_ids=["s0002"])
    rows=[]
    for p in [dict(valid_output=True,pred_agent_id="Worker",pred_step_id="s0002"),dict(valid_output=False,error="timeout"),dict(valid_output=False,error="invalid_output")]:
        rows.append({**p,**score_pair(p,label),"latency_ms":1})
    result=summary(rows)
    assert result["n"]==3 and result["joint_accuracy"]==1/3 and result["invalid_or_failed"]==2


def test_upstream_inconsistent_pair_not_repaired():
    result=score_pair(dict(valid_output=True,pred_agent_id="a",pred_step_id="s0002"),dict(gold_agent_ids=["b"],gold_step_ids=["s0002"]))
    assert result==dict(agent_correct=False,step_correct=True,joint_correct=False)
