"""Audit frozen edge evidence; shared page metadata alone cannot support propagation."""
import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import re
import time
from p3f_common import ROOT, OUT
from fa_exp.io import read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.eval.score import score_pair
from p2_common import public_actor
from p5_pair_consistency import development_records
from p5_local_goal import extract
from p5_evidence_sensitivity import historical
from p5_replacement_rules import replacements


BOUNDARY='\n\nInferred producer-to-consumer dependencies.'
CONTROL={'addressed reply','round dispatch','stage handoff','browser observation handoff'}


def viewport(body):
    return body.partition('The following text is visible in the viewport:')[2].partition('The following metadata was extracted from the webpage:')[0]


def page_urls(body):
    return re.findall(r'(?m)^(?:The web browser is open to the page|Here is a screenshot of) \[[^\n]*?\]\(([^)]+)\)',body)


def url_role(body,url):
    if body is None:return 'unknown'
    visible=viewport(body)
    visible=re.sub(r'''(?m)^\s*[\"\'](?:og:image|twitter:image|favicon)[\"\']\s*:\s*[\"\'][^\n]*$''','',visible)
    if url in visible or url in page_urls(body):return 'content'
    if re.search(r'[\"\'](?:og:image|twitter:image|favicon)[\"\']\s*:\s*[\"\']'+re.escape(url)+r'[\"\']',body):return 'metadata'
    return 'unknown'


def edges(state):
    if not state:return []
    _,sep,path=state.partition(BOUNDARY)
    if not sep:raise ValueError('frozen path section missing')
    graph_text=path.partition('\n\nAdditional observed details on dependency paths:')[0]
    records=[]
    for match in re.finditer(r'(?m)^(s\d+) -> (s\d+): ([^\n]+)$',graph_text):
        source,target,reason=match.groups();reasons=set(reason.split(', '))
        detail=re.search(r'(?m)^'+source+' -> '+target+r' \| artifact reference\n'+source+' and '+target+r' both reference ([^\n]+)',path)
        urls=[]
        if detail:
            url=detail[1].strip();bodies=[]
            for node in (source,target):
                try:bodies.append(extract(state,node)[1])
                except ValueError:bodies.append(None)
            roles=[url_role(body,url) for body in bodies]
            urls.append(dict(url=url,endpoint_roles=roles,role='metadata' if roles==['metadata','metadata'] else 'content' if roles==['content','content'] else 'unknown'))
        controls=sorted(CONTROL & reasons);exact_code='exact code reuse' in reasons
        content=any(u['role']=='content' for u in urls)
        records.append(dict(source=source,target=target,reasons=sorted(reasons),references=urls,
            control_evidence=controls,exact_code_reuse=exact_code,content_reference=content,
            accepted=bool(controls or exact_code or content),
            interpretation='Existing evidence supports a possible dependency, not proof that it carried an error.'))
    return records


def reachable(records,source,target,typed):
    if source==target:return True
    graph=defaultdict(list)
    for e in records:
        if not typed or e['accepted']:graph[e['source']].append(e['target'])
    seen={source};queue=deque([source])
    while queue:
        node=queue.popleft()
        for child in graph[node]:
            if child==target:return True
            if child not in seen:seen.add(child);queue.append(child)
    return False


def relation(records,base,proposal,typed):
    if base==proposal:return 'same'
    forward=reachable(records,base,proposal,typed);back=reachable(records,proposal,base,typed)
    return 'both' if forward and back else 'downstream' if forward else 'upstream' if back else 'unconnected'


def run(output):
    _,records=development_records();prior,parents=historical()
    old={r['trace_id']:r for r in read_jsonl(ROOT/'results/p5_request_coverage_v1/comparison/decisions.jsonl')}
    pending=[]
    for r in records:
        start=time.perf_counter_ns();key=r['trace_id'];base=r['base_answer']['choice'];p=prior[key]
        ee=edges(r['path_request']['state']) if r['path_request'] else []
        proposals=dict(origin=p['proposal'],margin=replacements(p['base'],p['review'])[0]['margin_only'] if p['review'] else base)
        relations={name:dict(all=relation(ee,base,value,False),typed=relation(ee,base,value,True)) for name,value in proposals.items()}
        selected=dict(p3_kev=base,excerpt_review=p['excerpt'],origin_veto=proposals['origin'],path_margin=proposals['margin'],expanded_combined=old[key]['selected']['expanded_combined'])
        for name,value in proposals.items():selected['typed_'+name]=value if relations[name]['typed']!='unconnected' else base
        semantic=selected['expanded_combined'];graph=selected['typed_origin']
        selected['typed_combined']=semantic if semantic!=base else graph
        if semantic!=base and graph!=base and semantic!=graph:selected['typed_combined']=base
        pending.append(dict(trace_id=key,selected=selected,edges=ee,relations=relations,route=r['route'],
            state_sha256=digest(r['path_request']['state']) if r['path_request'] else None,added_cpu_ms=(time.perf_counter_ns()-start)/1e6))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'decisions.jsonl',pending)
    write_json(output/'seals.json',dict(source_sha256=sha256_file(__file__),parent_artifacts=parents,
        semantic_decisions_sha256=sha256_file(ROOT/'results/p5_request_coverage_v1/comparison/decisions.jsonl'),decisions_sha256=sha256_file(output/'decisions.jsonl')))
    labels={r['trace_id']:r for r in read_jsonl(OUT/'evaluation/lr2e-5_s42/dev/scored_predictions.jsonl')};scored=[]
    for r,row in zip(records,pending,strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in r['headers']}
        scored.append({**row,'methods':{m:score_pair(dict(pred_step_id=s,pred_agent_id=actors[s],valid_output=True),labels[r['trace_id']]) for m,s in row['selected'].items()}})
    metrics={m:dict(n=len(scored),step=sum(r['methods'][m]['step_correct'] for r in scored),joint=sum(r['methods'][m]['joint_correct'] for r in scored),
        replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] for r in scored),wrong_replacements=sum(r['selected'][m]!=r['selected']['p3_kev'] and not r['methods'][m]['step_correct'] for r in scored),
        harmed=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][m]['step_correct'] for r in scored),rescued=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][m]['step_correct'] for r in scored)) for m in pending[0]['selected']}
    all_edges=[e for r in pending for e in r['edges']];primary=metrics['typed_combined'];old_metric=metrics['expanded_combined']
    report=dict(metrics=metrics,heldout_allowed=primary['step']>old_metric['step'] and primary['joint']>=old_metric['joint'] and primary['harmed']==0,
        edge_count=len(all_edges),accepted_edges=sum(e['accepted'] for e in all_edges),reference_roles=dict(Counter(u['role'] for e in all_edges for u in e['references'])),
        origin_connectivity_lost=sum(r['relations']['origin']['all']!='unconnected' and r['relations']['origin']['typed']=='unconnected' for r in pending),
        mean_added_cpu_ms=sum(r['added_cpu_ms'] for r in pending)/len(pending),new_model_calls=0,
        scope='Offline frozen-evidence reweighting. Earlier review, origin, local-reader and base costs remain. Reachability does not establish causality.')
    write_jsonl(output/'scored.jsonl',scored);write_jsonl(output/'changed_cases.jsonl',[r for r in scored if r['selected']['typed_combined']!=r['selected']['p3_kev']]);write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
