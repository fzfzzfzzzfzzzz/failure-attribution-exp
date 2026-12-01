"""Exact abstract control: observed provenance does not determine repair response."""
import argparse
from itertools import product
import json
from pathlib import Path
from fa_exp.io import write_json,write_jsonl,sha256_file


def rollout(responses,repair=None):
    """All observed actions are 1. A repair sets one action to 0 and reruns its suffix.

    Each binary response is the next node's output when its input changes to 0.
    Every node outputs 1 on the actually observed input 1. The logged edge means
    a possible handoff; it does not assert that the consumer causally uses input.
    This is an authored structural model, not execution of a real agent.
    """
    values=[0 if repair==0 else 1]
    for i,on_zero in enumerate(responses,1):
        values.append(0 if repair==i else 1 if values[-1] else on_zero)
    return values


def successful(responses,repair):
    return rollout(responses,repair)[-1]==0


def source(responses):
    return next(i for i in range(len(responses)+1) if successful(responses,i))


def active_success_queries(responses):
    """Binary search with an exact intervention oracle, an explicitly strong assumption."""
    lo=0;hi=len(responses);observations=[]
    while lo<hi:
        middle=(lo+hi)//2;answer=successful(responses,middle)
        observations.append(dict(repair_step=middle+1,success=answer))
        if answer:hi=middle
        else:lo=middle+1
    return lo,observations


def run(output):
    output.mkdir(parents=True,exist_ok=False);rows=[];summary=[]
    for length in (3,4,5,8):
        worlds=list(product((0,1),repeat=length-1));groups={}
        for response in worlds:
            observed=rollout(response);root=source(response)
            repairs=[successful(response,i) for i in range(length)]
            if observed!=[1]*length or repairs!=sorted(repairs):raise AssertionError('model invariant failed')
            chosen,queries=active_success_queries(response)
            if chosen!=root:raise AssertionError('exact intervention search failed')
            groups[root+1]=groups.get(root+1,0)+1
            rows.append(dict(length=length,repair_response=list(response),observed_state=observed,
                possible_dependency_edges=[[i,i+1] for i in range(1,length)],earliest_successful_repair=root+1,
                repair_success=repairs,oracle_queries=queries,oracle_choice=chosen+1))
        current=[r for r in rows if r['length']==length]
        summary.append(dict(length=length,models=len(worlds),distinct_observed_traces=1,
            possible_decisive_steps=sorted(groups),source_model_counts=groups,
            observed_first_occurrence=1,models_where_first_occurrence_matches=groups[1],
            exact_intervention_oracle_correct=len(current),
            mean_oracle_queries=sum(len(r['oracle_queries']) for r in current)/len(current),
            maximum_oracle_queries=max(len(r['oracle_queries']) for r in current)))
    examples=[r for r in rows if r['length']==3]
    write_jsonl(output/'worlds.jsonl',rows)
    result=dict(results=summary,three_node_examples=examples,source_sha256=sha256_file(__file__),
        new_model_calls=0,real_program_or_agent_interventions=0,benchmark_labels_read=False,
        assumptions='Binary chronological chain. Observed input1 always maps to1. Unobserved input0 maps to an authored0/1 response. Repair sets the selected action to0 and deterministically recomputes descendants. Task success means final0. Public handoff edges may overapproximate causal use.',
        interpretation='Even the complete observed state and handoff graph do not identify earliest successful repair without constraining off-observation responses. This differs from I63 loss of error identity: here the intervention semantics are missing. It is a classical causal-identification boundary, not a new attribution algorithm or a benchmark error bound.',
        limits='Uniformly enumerated model counts are not empirical probabilities. These models do not reproduce the Pro injection pipeline. A fully specified executable transition or trusted repair observation could remove ambiguity. LLM guesses about hypothetical repair outcomes are not the exact oracle used here.')
    write_json(output/'metrics.json',result);print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
