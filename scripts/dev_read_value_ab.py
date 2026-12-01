"""Label-blind paired reader for the 140-trace development split, with a two-read fork tree."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import time

from p3f_common import ROOT
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.prompts.build import Encoder
from fa_exp.models.kev import KevSystemOne
from p2_common import body_hash, public_actor
from p5_graph import Step, dependency_edges, STATE_BOUNDARY
from p5_raw_edges import load_public_logs, raw_graph

DEST = ROOT / 'results/dev_read_value_ab_20261127'
PLAN = DEST / 'public_cases.jsonl'
TAG = 'lr2e-5_s42'
MARK = '\n[...unopened...]\n'
LABELS = {
    'direct': 'Opening this record could directly check a still disputed input, output, or task requirement.',
    'lead': 'Opening this record could point to a specific source to check in another read.',
    'other': 'The currently visible evidence gives no specific reason to prioritize this record.'
}
VALUE = ('Select the expected use of opening the named step, based only on its visible index, references '
         'and currently read evidence. Which option best describes its value for identifying the earliest '
         'decisive step? An innocent messenger may be worth reading. Do not guess the hidden contents.')
READ = 64
MENU = 3
HOPS = 2


def tie(tid, sid):
    return digest(['20261127-readvalue', tid, sid])


def prepare():
    if (DEST/'freeze.json').exists():
        raise FileExistsError('A frozen plan already exists.')
    cfg = read_json(ROOT/'data/splits/p3_formal_v1_freeze.json')
    enc = Encoder(ROOT/cfg['prompt_config']['tokenizer_json'])
    meta = {r['trace_id']: r for r in read_jsonl(ROOT/'results/p3_formal_v1/input_audit.jsonl') if r['split']=='dev'}
    assert len(meta)==140 and set(meta)==set(cfg['splits']['dev'])
    traces = {r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in meta}
    raw_cases = [dict(trace_id=tid, subset=r['subset'], headers=[{k:s[k] for k in ('step_id','kind','agent_id')}
                 for s in traces[tid]['steps']]) for tid,r in meta.items()]
    load_public_logs(ROOT,raw_cases,{tid:t['steps'] for tid,t in traces.items()})
    cases=[]
    for raw in raw_cases:
        tid=raw['trace_id']
        req=read_json(ROOT/'data/processed/p3_formal_v1/dev'/(tid+'.json'))
        assert body_hash(req)==meta[tid]['request_sha256']
        prefix=req['state'].split(STATE_BOUNDARY,1)[0]
        criteria=req['questions']['decisive_step']['criteria']
        steps=[]; cards={}; catalogue={}
        for s,obs in zip(traces[tid]['steps'],raw['raw_steps'],strict=True):
            sid=s['step_id']; full=s['content']; offsets=enc.tokenizer.encode(full,add_special_tokens=False).offsets
            visible=full
            if len(offsets)>=32+READ+12:
                start=offsets[32][0]; end=offsets[32+READ-1][1]; tail=offsets[-12][0]
                if start<end<=tail:
                    visible=full[:start]+MARK+full[tail:]
                    if sid in criteria:
                        cards[sid]=full[start:end]
                        catalogue[sid]=dict(char_start=start,char_end=end,source_tokens=READ)
            actor=s['agent_id'] or 'environment'
            steps.append(Step(sid,actor,s['kind'],visible))
            obs['text']=visible
            obs['calls']=[dict(id=c['id'],name=c['name'],args={}) for c in obs['calls']]
        base=prefix+STATE_BOUNDARY+'\n\n'.join(f'{s.id} | Agent {s.actor} | {s.kind}\n{s.text}' for s in steps)
        indexed=base+'\n'+'\n'.join(criteria.values())
        for sid in list(cards):
            if cards[sid] in indexed:
                del cards[sid]; del catalogue[sid]
        _,edges=raw_graph(raw,steps,dependency_edges(steps),prefix)
        edges=[asdict(e) for e in edges if set(e.evidence)-{'phrase_reuse','observed_answer_match'}]
        public=dict(trace_id=tid,group_id=meta[tid]['group_id'],subset=raw['subset'],base=base,
                    model=req['model'],question=req['questions']['decisive_step'],edges=edges,cards=cards,
                    offsets=catalogue,actors={s.id:public_actor(s.actor) for s in steps},original_request_hash=body_hash(req))
        cases.append(public)
        assert enc.count_request(verdict_request(public,()))<=8192
    write_jsonl(PLAN,cases)
    fp=ROOT/'data/splits/p3_formal_v1_freeze.json'
    write_json(DEST/'freeze.json',dict(cases=len(cases),groups=len({r['group_id'] for r in cases}),
        plan_sha256=sha256_file(PLAN),experiment_code_sha256=sha256_file(__file__),formal_protocol_hash=digest(read_json(fp)),
        checkpoint=read_json(ROOT/'results/p3_formal_v1/selection.json')['checkpoints'][TAG],
        view='All 140 original dev traces. Keep up to 32 first+12 last source tokens per long step; steps shorter than 108 are intact. Fresh shared initial Top3.',
        graph='Published protocol metadata and compact text only; direct in/out edges, remove pure phrase reuse or answer matches.',
        budget='2 distinct reads of 64 source tokens (leftmost unexposed span), at most 3 legal options by graph weight and SHA tie. Stop only when no eligible option or budget exhausted.',
        read_cost='All eligible steps are attribution candidates; a top-3 step can be opened if adjacent to another active step. Coverage outside initial top-3 reported separately.',
        A='Highest current attribution probability on the menu.',B='Per-card direct + 0.5*lead choice probability. Single menu action forced for both. Hash tie.',
        blind_forks='All legal first choices; all legal second choices for each first choice. For like-for-like first-choice value, continue with A in both branches.',
        scoring='Full dev exact Step, Joint; paired rescues/harms, visited outside Top3, fixed-budget attainable headroom and 2000 task-group paired bootstrap.',
        max_input_tokens=8192))
    print('frozen',len(cases),'eligible cards',sum(map(lambda c:len(c['cards']),cases)),flush=True)


def state(c,opened):
    # Canonical order allows identical evidence sets to share an identical verdict request.
    return c['base']+''.join('\n\nAdditional original record from '+s+':\n'+c['cards'][s] for s in sorted(opened))


def verdict_request(c,opened):
    return dict(model=c['model'],state=state(c,opened),questions={'decisive_step':c['question']})


def menu(c,seeds,opened):
    anchors=set((*seeds,*opened))
    candidates=defaultdict(list)
    for edge in c['edges']:
        u,v=edge['source'],edge['target']
        for anchor,target in ((u,v),(v,u)):
            if anchor in anchors and target not in opened and target in c['cards']:
                candidates[target].append(edge)
    by_priority=sorted(candidates,key=lambda s:(-max(e['weight'] for e in candidates[s]),tie(c['trace_id'],s)))
    return {s:candidates[s] for s in by_priority[:MENU]}


def value_request(c,opened,seeds,current,sid,edges):
    hints=', '.join(f"{e['source']} -> {e['target']} ({', '.join(e['evidence'])})" for e in edges)
    context=(state(c,opened)+'\n\nInitial candidate steps: '+', '.join(seeds)+
             '\nCurrent leading candidate: '+current+'\nRecord considered for reading: '+sid+
             '\nVisible links: '+hints)
    return dict(model=c['model'],state=context,questions={'read_use':dict(type='choice',instructions=VALUE,criteria=LABELS)})


class MeasuredCalls:
    def __init__(self,port):
        self.freeze=read_json(DEST/'freeze.json')
        assert self.freeze['plan_sha256']==sha256_file(PLAN)
        cfg=read_json(ROOT/'data/splits/p3_formal_v1_freeze.json')
        self.enc=Encoder(ROOT/cfg['prompt_config']['tokenizer_json'])
        self.client=KevSystemOne('http://127.0.0.1:'+str(port),timeout=120)
        path=DEST/'model_calls.jsonl'
        self.cache={r['key']:r for r in read_jsonl(path)} if path.exists() else {}
        self.stream=path.open('a',encoding='utf8')

    def __call__(self,tid,kind,req):
        key=body_hash(req)
        if key not in self.cache:
            tokens=self.enc.count_request(req)
            if tokens>8192:
                raise ValueError((tid,kind,tokens))
            then=time.perf_counter()
            response=self.client.predict(req)
            wall=(time.perf_counter()-then)*1000
            identity=response['provenance']['checkpoint_identity']
            assert identity['tag']==TAG and identity['protocol_hash']==self.freeze['formal_protocol_hash']
            assert all(identity[k]==v for k,v in self.freeze['checkpoint'].items())
            assert response['usage']['input_tokens']==tokens
            r=dict(key=key,trace_id=tid,kind=kind,input_tokens=tokens,roundtrip_ms=wall,response=response)
            self.stream.write(json.dumps(r,ensure_ascii=False)+'\n');self.stream.flush();self.cache[key]=r
        result=self.cache[key]['response']['answers'][next(iter(req['questions']))]
        return key,result


def run_case(c,ask):
    tid=c['trace_id']
    base_key,initial=ask(tid,'base',verdict_request(c,()))
    rank=sorted(initial['probabilities'],key=lambda s:(s!=initial['choice'],-initial['probabilities'][s],tie(tid,s)))
    seeds=rank[:3]; nodes={}; pathA=[];pathB=[]
    def visit(opened):
        index=','.join(opened)
        if index in nodes:
            return nodes[index]
        key,decision=ask(tid,'base' if not opened else 'verdict',verdict_request(c,opened))
        n=dict(opened=list(opened),choice=decision['choice'],judgment=key,menu={})
        nodes[index]=n
        if len(opened)==HOPS:
            return n
        options=menu(c,seeds,opened)
        n['menu']=options
        if options:
            n['A']=max(options,key=lambda s:(decision['probabilities'][s],tie(tid,s)))
        for sid in options:
            visit((*opened,sid))
        return n

    root=visit(())
    def rollout(arm,path):
        queries=[base_key]
        while len(path)<HOPS:
            n=visit(tuple(path))
            if not n['menu']:break
            if arm=='A':
                nxt=n['A']
            elif len(n['menu'])==1:
                nxt=next(iter(n['menu']))
                n['B']=nxt
            else:
                values={}; refs={}
                for sid,edges in n['menu'].items():
                    key,r=ask(tid,'read_value',value_request(c,path,seeds,n['choice'],sid,edges))
                    p=r['probabilities'];values[sid]=p['direct']+.5*p['lead'];refs[sid]=key;queries.append(key)
                n['B']=nxt=max(values,key=lambda s:(values[s],tie(tid,s)))
                n['values']=values;n['value_requests']=refs
            path.append(nxt);queries.append(visit(tuple(path))['judgment'])
        return dict(opened=path,pred_step=visit(tuple(path))['choice'],request_keys=queries)
    a=rollout('A',pathA); b=rollout('B',pathB)
    forks=[]
    for sid in root['menu']:
        first=visit((sid,)); cont=first.get('A')
        last=visit((sid,cont)) if cont else first
        forks.append(dict(first=sid,one_read=first['choice'],continuation=cont,final=last['choice']))
    return dict(trace_id=tid,group_id=c['group_id'],subset=c['subset'],seeds=seeds,base=initial['choice'],
                A=a,B=b,forks=forks,nodes=list(nodes.values()))


def run(port):
    api=MeasuredCalls(port)
    path=DEST/'branches.jsonl'
    finished={r['trace_id'] for r in read_jsonl(path)} if path.exists() else set()
    try:
        with path.open('a',encoding='utf8') as out:
            for i,c in enumerate(read_jsonl(PLAN),1):
                if c['trace_id'] in finished:continue
                record=run_case(c,api)
                out.write(json.dumps(record,ensure_ascii=False)+'\n');out.flush()
                if i%5==0 or i==1: print(i,'/140',len(api.cache),'native calls',flush=True)
    finally:
        api.stream.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','run'])
    p.add_argument('--port',type=int,default=18934)
    a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:run(a.port)

