"""Conservative witness source sets: finite probe agreement is not proof of inheritance."""
import argparse
import json
from pathlib import Path
import re
from p3f_common import ROOT, OUT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from fa_exp.eval.score import score_pair
from p2_common import public_actor
from p5_pair_consistency import development_records
from p5_verified_gate import signatures


def infer_sources(order,edges,observations,terminal,candidates,verified_inheritance=None):
    """Observations: None=unknown, ''=proven pass, nonempty string=failed fingerprint.

    Fingerprints are witness-specific. Stable residuals propagate, a proven pass
    clears that witness only, and changes of an existing residual remain ambiguous.
    """
    if len(set(order))!=len(order) or terminal not in order:raise ValueError('invalid node order')
    position={v:i for i,v in enumerate(order)};parents={v:[] for v in order}
    for u,v in set(map(tuple,edges)):
        if u not in position or v not in position or position[u]>=position[v]:raise ValueError('non-forward edge')
        parents[v].append(u)
    if not set(candidates)<=set(order):raise ValueError('candidate outside graph')
    results={};states={}
    for witness,values in observations.items():
        if set(values)!=set(order):raise ValueError('missing observation must be explicit unknown')
        roots={}
        for v in order:
            current=values[v]
            if current=='':roots[v]=set();continue
            ps=parents[v]
            if current is None:
                roots[v]={v}|set().union(*(roots[u] for u in ps))
                continue
            if not ps:roots[v]={v};continue
            matching=[u for u in ps if values[u]==current]
            allowed=set(map(tuple,verified_inheritance[witness])) if verified_inheritance is not None and witness in verified_inheritance else None
            carrying=[u for u in matching if allowed is None or (u,v) in allowed]
            unverified=[u for u in matching if u not in carrying]
            unknown=[u for u in ps if values[u] is None]
            changed=[u for u in ps if values[u] not in (None,'',current)]
            inherited=set().union(*(roots[u] for u in carrying+unknown+changed+unverified))
            # A matching upstream witness explains propagation. An unknown or
            # changed parent keeps the possibility of local introduction open.
            roots[v]=inherited|({v} if not carrying or unknown or changed or unverified else set())
        states[witness]={v:sorted(r) for v,r in roots.items()}
        if values[terminal] not in (None,''):
            # An out-of-candidate source prevents falsely forcing a candidate.
            results[witness]=set(roots[terminal])
    common=set.intersection(*results.values()) if results else set()
    selected=next(iter(common)) if len(common)==1 and common<=set(candidates) else None
    return dict(active_witnesses={k:sorted(v) for k,v in results.items()},common_sources=sorted(common),
                unique_candidate=selected,source_states=states)


def development(output):
    parent,records=development_records();runtime=signatures()
    ap=ROOT/'results/p5_affine_handoff_v1/audit_r2/audit.json';affine=read_json(ap)
    if affine['source_sha256']!=sha256_file(ROOT/'scripts/p5_affine_handoff.py'):
        raise ValueError('affine verifier differs')
    grouped={}
    for row in affine['results']:grouped.setdefault(row['trace_id'],[]).append(row)
    pending=[];audits=[]
    for record in records:
        key=record['trace_id'];base=record['base_answer']['choice'];selected=base;blind=base
        if record['route']=='review' and key in grouped:
            rows=sorted(grouped[key],key=lambda r:r['step_id'])
            order=['s0001']+[r['step_id'] for r in rows]
            state=record['path_request']['state']
            edges=[(a,b) for a,b in re.findall(r'^(s\d+) -> (s\d+):',state,re.M) if a in order and b in order]
            # This adapter currently requires every adjacent version's handoff
            # to be in the frozen graph. It does not invent edges.
            if not all((a,b) in edges for a,b in zip(order,order[1:])):raise ValueError('required public handoff absent')
            obs={};inheritance={}
            for component in ('initial','increment','position'):
                plan=rows[0]['components'][component]['plan_residual']
                values={'s0001':json.dumps(plan,sort_keys=True) if plan else ''}
                for row in rows:
                    residual=row['components'][component]['code_residual']
                    values[row['step_id']]=json.dumps(residual,sort_keys=True) if residual else ''
                obs['affine:'+component]=values
            tested=runtime[key]
            # Exact probe/relation identity is a certificate identity. Unknown
            # for the non-executable plan is essential; do not call it a pass.
            for probe,relation in sorted(set().union(*tested.values())):
                witness=f'run:{probe}:{relation}'
                by_step={r['step_id']:r for r in rows}
                inheritance[witness]=[(a,b) for a,b in edges if a in by_step and b in by_step and by_step[a]['code_sha256']==by_step[b]['code_sha256']]
                obs[witness]={'s0001':None,**{
                    row['step_id']:'violation' if (probe,relation) in tested[row['step_id']] else '' for row in rows}}
            result=infer_sources(order,edges,obs,order[-1],record['pool'],inheritance)
            if result['unique_candidate']:selected=result['unique_candidate']
            options=sorted(s for s,v in tested.items() if v and s in record['pool'])
            if options:blind=options[0]
            audits.append(dict(trace_id=key,order=order,edges=edges,candidates=record['pool'],observations=obs,verified_inheritance=inheritance,result=result))
        pending.append(dict(trace_id=key,route=record['route'],selected={'p3_kev':base,'identity_blind':blind,'witness_flow':selected}))
    output.mkdir(parents=True,exist_ok=False)
    write_jsonl(output/'decisions.jsonl',pending);write_json(output/'graph_audit.json',audits)
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/parent['tag']/'dev/scored_predictions.jsonl')}
    scored=[]
    for record,row in zip(records,pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in record['headers']}
        methods={m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[row['trace_id']]) for m,s in row['selected'].items()}
        scored.append({**row,'methods':methods})
    metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),
        joint=sum(r['methods'][m]['joint_correct'] for r in scored),
        replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),
        wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
        harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),
        rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored))
        for m in ('p3_kev','identity_blind','witness_flow')}
    old=read_json(ROOT/'results/p5_origin_validation_v1/full_dev_audit/metrics.json')['metrics']['excerpt_review']
    report=dict(metrics=metrics,heldout_allowed=all(metrics['witness_flow']['step']>b['step'] and metrics['witness_flow']['joint']>=b['joint'] for b in (metrics['p3_kev'],metrics['identity_blind'],old)),
        supported_trajectories=len(audits),supported_task_families=1,new_model_calls=0,
        source_sha256=sha256_file(__file__),affine_audit_sha256=sha256_file(ap),
        source={n:sha256_file(ROOT/'scripts'/n) for n in ('p5_witness_flow_conservative.py','p5_affine_handoff.py','p5_verified_gate.py','p5_joint_evidence.py')},
        scope='Exploratory fixed-development prototype with one registered verifier family; graph inference is observational, not a full-system intervention.')
    write_jsonl(output/'scored_predictions.jsonl',scored);write_json(output/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();development(a.output)
