from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kev_investigation_policy import ARMS, final_request, route_request, run_arm
from kev_recursive_full_run import complete_state


def graph_case():
    ids = [f"s000{i}" for i in range(1, 7)]
    eligible = ids[:5]
    parents = {sid: [] for sid in eligible}
    children = {sid: [] for sid in eligible}
    for left, right in [(0, 3), (1, 3), (2, 3), (3, 4)]:
        children[ids[left]].append(ids[right])
        parents[ids[right]].append(ids[left])
    children[ids[0]].append(ids[5])  # A read-only observation is still visible in the full state.
    return dict(task_query="Test task", steps=[dict(step_id=s, agent_id="a", kind="log", content=s) for s in ids],
                criteria={s: "step " + s for s in eligible}, dependency_parents=parents,
                dependency_children=children, baseline_ranked=eligible, baseline_choice=eligible[0])


@pytest.mark.parametrize("arm", ARMS)
def test_direct_move_without_scores_and_original_single_endpoint(arm):
    case = graph_case()
    state = complete_state(case)
    observed = []

    def ask(req):
        q = req["questions"]["decisive_step"]
        assert req["state"] == state
        assert "s0006" in state and "s0006" not in q["criteria"]
        assert list(q["criteria"]) == sorted(q["criteria"])
        observed.append(req)
        return {"choice": "s0004", "key": str(len(observed))}

    branches, prediction, route, final_key = run_arm(case, state, arm, ask)
    assert [b["path"] for b in branches] == [[s, "s0004"] for s in case["baseline_ranked"][:3]]
    assert {b["stop"] for b in branches} == {"selected_current"}
    assert (len(observed), prediction, route, final_key) == (6, "s0004", "single_endpoint", None)


def test_archive_compatible_final_and_stop_at_cycle():
    case = graph_case()
    state = complete_state(case)
    requests = []
    choices = iter(["s0004", "s0001", "s0002", "s0003", "s0002"])

    def ask(req):
        requests.append(req)
        return {"choice": next(choices), "key": f"k{len(requests)}"}

    branches, prediction, route, key = run_arm(case, state, "joint", ask)
    assert branches[0]["path"] == ["s0001", "s0004"]
    assert branches[0]["stop"] == "cycle"
    assert branches[0]["rounds"][-1]["choice"] == "s0001"
    assert (prediction, route, key) == ("s0002", "compare_endpoints", "k5")
    assert requests[-1] == final_request(case, state, ["s0002", "s0003", "s0004"])
    assert requests[0] == route_request(case, state, "joint", "s0001", ["s0001", "s0004"])


def test_no_choice_when_no_neighbors_and_no_movement_preserves_top_one():
    case = graph_case()
    for sid in case["baseline_ranked"][:3]:
        case["dependency_children"][sid] = ["s0006"]

    def unexpected_request(_):
        pytest.fail("No native questions are needed when all three seeds are isolated.")

    branches, prediction, route, key = run_arm(case, complete_state(case), "investigate", unexpected_request)
    assert all(b["stop"] == "no_eligible_neighbor" and b["evaluated"] == [b["seed"]] for b in branches)
    assert (prediction, route, key) == (case["baseline_choice"], "baseline_no_movement", None)
