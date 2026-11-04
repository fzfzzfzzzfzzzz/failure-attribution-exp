from copy import deepcopy
from fa_exp.prompts.build import build_request,chronological_blocks


def test_full_prompt_does_not_truncate_short_trace(encoder,trace):
    _,info=build_request(trace,encoder,{})
    assert not info["truncated"] and info["full_input_tokens"]==info["input_tokens"]


def test_uniform_budget_preserves_every_step_and_agent(encoder,trace):
    t=deepcopy(trace)
    for step in t["steps"]:step["content"]="Word "*10000+" Error: file not found "
    request,info=build_request(t,encoder,dict(max_input_tokens=1024))
    assert info["input_tokens"]<=1024 and info["full_input_tokens"]>8192
    assert info["truncated"] and len(info["truncation"])==3
    for step in t["steps"]:
        assert step["step_id"] in request["state"] and step["agent_id"] in request["state"]


def test_candidate_permutation_does_not_change_candidate_set(encoder,trace):
    a,info_a=build_request(trace,encoder,{},order_seed=42)
    b,info_b=build_request(trace,encoder,{},order_seed=42)
    c,info_c=build_request(trace,encoder,{},order_seed=43)
    assert a==b and info_a==info_b
    assert set(info_a["candidate_order"])==set(info_c["candidate_order"])


def test_hierarchy_includes_all_candidates_once():
    candidates=[f"s{i:04d}" for i in range(1,602)]
    blocks=chronological_blocks(candidates)
    assert [len(b) for b in blocks]==[255,255,91]
    assert sum(blocks,[])==candidates
