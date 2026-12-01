"""Direct next-step choices on the frozen Kev dependency graph."""
from kev_final_evidence_run import request
from kev_recursive_train_run import INSTRUCTIONS


ARMS = ("investigate", "joint")
ACTION = (
    "You are tracing a failed execution. The current investigation step is {pivot}. "
    "Select one next step from the listed dependency neighbors, or select {pivot} to stop at the "
    "current step if no listed neighbor is a better place to investigate. "
)
EVIDENCE = (
    "Consider how following a step could help distinguish which earlier or later action was "
    "responsible for the failure, for example by revealing the source or use of a disputed "
    "claim, decision, or artifact. A correctly executed step can contain useful evidence. "
)
PROMPTS = {
    "investigate": ACTION + EVIDENCE + "Choose solely for this investigative value.",
    "joint": ACTION + EVIDENCE + "Also consider how likely the step itself is to be the decisive "
            "error whose correction would avert the failure. Choose the next step based on "
            "investigative value and suspicion together.",
}


def route_request(case, state, arm, pivot, candidates):
    criteria = {sid: case["criteria"][sid] for sid in candidates}
    return request(state, PROMPTS[arm].format(pivot=pivot), criteria)


def final_request(case, state, endpoints):
    criteria = {sid: case["criteria"][sid] for sid in endpoints}
    return request(state, INSTRUCTIONS["v3"], criteria)


def run_arm(case, state, arm, ask):
    if arm not in ARMS:
        raise ValueError(f"Unsupported investigation policy: {arm}")
    seeds = case["baseline_ranked"][:3]
    criteria = case["criteria"]
    if not seeds or seeds[0] != case["baseline_choice"] or not set(seeds) <= criteria.keys():
        raise ValueError("Frozen baseline ranking mismatch")
    position = {s["step_id"]: i for i, s in enumerate(case["steps"])}

    def ordered(ids):
        return sorted(set(ids), key=position.__getitem__)

    branches = []
    for seed in seeds:
        path = [seed]
        rounds = []
        evaluated = set()
        while True:
            pivot = path[-1]
            neighbors = case["dependency_parents"][pivot] + case["dependency_children"][pivot]
            candidates = ordered(sid for sid in [pivot, *neighbors] if sid in criteria)
            evaluated.update(candidates)
            if len(candidates) == 1:
                stop = "no_eligible_neighbor"
                break
            decision = ask(route_request(case, state, arm, pivot, candidates))
            choice = decision["choice"]
            if choice not in candidates:
                raise ValueError(f"Kev selected an ineligible neighbor of {pivot}: {choice}")
            rounds.append(dict(pivot=pivot, candidates=candidates, choice=choice, judgment=decision["key"]))
            if choice == pivot:
                stop = "selected_current"
                break
            if choice in path:
                stop = "cycle"
                break
            path.append(choice)
        branches.append(dict(seed=seed, path=path, rounds=rounds, evaluated=ordered(evaluated), stop=stop))

    endpoints = ordered(branch["path"][-1] for branch in branches)
    if all(len(branch["path"]) == 1 for branch in branches):
        return branches, seeds[0], "baseline_no_movement", None
    if len(endpoints) == 1:
        return branches, endpoints[0], "single_endpoint", None
    decision = ask(final_request(case, state, endpoints))
    if decision["choice"] not in endpoints:
        raise ValueError(f"Kev selected an ineligible final endpoint: {decision['choice']}")
    return branches, decision["choice"], "compare_endpoints", decision["key"]
