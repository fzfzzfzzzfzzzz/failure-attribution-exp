"""Measure which graph structures the fixed public review views actually contain."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file


def shape(nodes, edges):
    nodes=set(nodes);edges=set(edges)
    if any(u not in nodes or v not in nodes for u,v in edges):raise ValueError('edge outside observed graph')
    incoming={n:set() for n in nodes};outgoing={n:set() for n in nodes}
    for u,v in edges:outgoing[u].add(v);incoming[v].add(u)
    degree={n:len(incoming[n]) for n in nodes};queue=deque(n for n in nodes if degree[n]==0);order=[]
    while queue:
        n=queue.popleft();order.append(n)
        for v in outgoing[n]:
            degree[v]-=1
            if degree[v]==0:queue.append(v)
    seen=set();components=[]
    for n in sorted(nodes):
        if n in seen:continue
        group={n};stack=[n];seen.add(n)
        while stack:
            v=stack.pop()
            for w in outgoing[v]|incoming[v]:
                if w not in seen:seen.add(w);group.add(w);stack.append(w)
        components.append(sorted(group))
    joins=sorted(n for n in nodes if len(incoming[n])>1)
    forks=sorted(n for n in nodes if len(outgoing[n])>1)
    gaps=Counter(int(v[1:])-int(u[1:]) for u,v in edges)
    acyclic=len(order)==len(nodes)
    return dict(nodes=len(nodes),edges=len(edges),acyclic=acyclic,joins=joins,forks=forks,
        isolated=sorted(n for n in nodes if not incoming[n] and not outgoing[n]),
        components=components,step_gaps={str(k):v for k,v in sorted(gaps.items())},
        chain_forest=acyclic and not joins and not forks,
        single_path=acyclic and not joins and not forks and len(components)==1,
        edge_list=[list(e) for e in sorted(edges)])


def run(output):
    roots={'original':ROOT/'results/p5_transport_v1/features',
           'same_text_closure':ROOT/'results/p5_closure_transport_v1/features'}
    parents={};decisions=[];summaries={};original={}
    for arm,directory in roots.items():
        summaries[arm]={}
        for split in ('train','dev'):
            path=directory/f'{split}_features.jsonl';rows=list(read_jsonl(path));parents[str(path.relative_to(ROOT))]=sha256_file(path)
            if arm=='original':original[split]={r['trace_id']:r for r in rows}
            if {r['trace_id'] for r in rows}!=set(original[split]):raise ValueError('population differs')
            for r in rows:
                old=original[split][r['trace_id']]
                for k in ('route','pool','base_answer','path_request_sha256','state_sha256'):
                    if r[k]!=old[k]:raise ValueError('fixed protocol differs: '+k)
            reviews=[r for r in rows if r['route']=='review']
            summaries[arm][split]={}
            for layer in ('accepted','all_proposed'):
                stats=[];reasons=Counter()
                for r in reviews:
                    selected=[e for e in r['edges'] if layer=='all_proposed' or e['accepted']]
                    outside=[e for e in selected if e['source'] not in r['nodes'] or e['target'] not in r['nodes']]
                    effective=[e for e in selected if e not in outside]
                    value=shape(r['nodes'],[(e['source'],e['target']) for e in effective])
                    value.update(stored_unique_edges=len({(e['source'],e['target']) for e in selected}),
                        outside_observed_nodes=[dict(source=e['source'],target=e['target']) for e in outside])
                    for e in selected:reasons.update(e.get('reasons',[]))
                    stats.append(value);decisions.append(dict(arm=arm,split=split,layer=layer,trace_id=r['trace_id'],
                        path_request_sha256=r['path_request_sha256'],**value))
                gaps=Counter()
                for v in stats:gaps.update(v['step_gaps'])
                summaries[arm][split][layer]=dict(n_total=len(rows),review_traces=len(reviews),
                    unique_effective_edges=sum(v['edges'] for v in stats),
                    stored_unique_edges=sum(v['stored_unique_edges'] for v in stats),
                    outside_observed_edges=sum(len(v['outside_observed_nodes']) for v in stats),
                    traces_with_join=sum(bool(v['joins']) for v in stats),
                    traces_with_fork=sum(bool(v['forks']) for v in stats),chain_forests=sum(v['chain_forest'] for v in stats),
                    single_paths=sum(v['single_path'] for v in stats),traces_with_cycle=sum(not v['acyclic'] for v in stats),
                    traces_with_isolated_nodes=sum(bool(v['isolated']) for v in stats),step_gaps=dict(gaps),
                    proposed_reason_counts=dict(reasons))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'trace_topologies.jsonl',decisions)
    report=dict(source_sha256=sha256_file(__file__),parents=parents,summary=summaries,
        fixed_population_pool_gate_base_and_path_parity=True,private_labels_read=False,new_model_calls=0,
        scope='Public structural support audit only. Effective edges use the same observed-node membership check as I71; stored edges outside this set are explicitly retained in the audit. Proposed edges include rejected evidence and cannot be treated as true causal relations. Chain forests can still carry useful semantic edge states; sparse topology is not proof all graph algorithms are useless. No new attribution scores or heldout evaluation.')
    write_json(output/'audit.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
