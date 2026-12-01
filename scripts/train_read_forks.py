"""Measure every legal read fork of the frozen development assay on formal P3 training tasks."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import queue
import shlex
import subprocess
import threading
import time

import dev_read_value_ab as dev
from dev_read_value_service import REMOTE
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder
from p2_common import body_hash, public_actor
from p5_graph import Step, dependency_edges, STATE_BOUNDARY
from p5_raw_edges import load_public_logs, raw_graph

ROOT = dev.ROOT
DEST = ROOT/'results/train_read_forks_20261127'
PLAN = DEST/'public_cases.jsonl'
N = 1181


def project(trace, raw, meta, enc):
    tid=trace['trace_id']
    req=read_json(ROOT/'data/processed/p3_formal_v1'/meta['split']/(tid+'.json'))
    if body_hash(req)!=meta['request_sha256']:
        raise ValueError('Changed original request '+tid)
    prefix=req['state'].split(STATE_BOUNDARY,1)[0]
    criteria=req['questions']['decisive_step']['criteria']
    steps=[];cards={};offsets={}
    for step,obs in zip(trace['steps'],raw['raw_steps'],strict=True):
        sid=step['step_id']; full=step['content']
        pos=enc.tokenizer.encode(full,add_special_tokens=False).offsets
        visible=full
        if len(pos)>=32+dev.READ+12:
            start=pos[32][0];end=pos[32+dev.READ-1][1];tail=pos[-12][0]
            if start<end<=tail:
                visible=full[:start]+dev.MARK+full[tail:]
                if sid in criteria:
                    cards[sid]=full[start:end]
                    offsets[sid]=dict(char_start=start,char_end=end,source_tokens=dev.READ)
        steps.append(Step(sid,step['agent_id'] or 'environment',step['kind'],visible))
        obs['text']=visible
        obs['calls']=[dict(id=a['id'],name=a['name'],args={}) for a in obs['calls']]
    text=prefix+STATE_BOUNDARY+'\n\n'.join(f'{s.id} | Agent {s.actor} | {s.kind}\n{s.text}' for s in steps)
    indexed=text+'\n'+'\n'.join(criteria.values())
    for sid in list(cards):
        if cards[sid] in indexed:
            del cards[sid];del offsets[sid]
    _,edges=raw_graph(raw,steps,dependency_edges(steps),prefix)
    return dict(trace_id=tid,group_id=meta['group_id'],subset=raw['subset'],base=text,model=req['model'],
        question=req['questions']['decisive_step'],
        edges=[asdict(e) for e in edges if set(e.evidence)-{'phrase_reuse','observed_answer_match'}],
        cards=cards,offsets=offsets,actors={s.id:public_actor(s.actor) for s in steps},original_request_hash=body_hash(req))


def prepare():
    if (DEST/'freeze.json').exists(): raise FileExistsError('Plan already frozen')
    cfg=read_json(ROOT/'data/splits/p3_formal_v1_freeze.json')
    enc=Encoder(ROOT/cfg['prompt_config']['tokenizer_json'])
    dev_rows=list(read_jsonl(dev.PLAN))
    controls={c['trace_id']:c for c in dev_rows[::19]}
    meta={r['trace_id']:r for r in read_jsonl(ROOT/'results/p3_formal_v1/input_audit.jsonl')
          if r['split']=='train' or r['trace_id'] in controls}
    tids=set(cfg['splits']['train'])
    assert len(tids)==N and set(meta)-set(controls)==tids
    traces={r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in meta}
    raw=[dict(trace_id=k,subset=r['subset'],headers=[{p:s[p] for p in ('step_id','kind','agent_id')} for s in traces[k]['steps']])
         for k,r in meta.items()]
    load_public_logs(ROOT,raw,{k:t['steps'] for k,t in traces.items()})
    cases=[]
    for item in raw:
        tid=item['trace_id']; case=project(traces[tid],item,meta[tid],enc)
        if tid in controls:
            if digest(case)!=digest(controls[tid]): raise ValueError('Development protocol mismatch '+tid)
        else:
            if enc.count_request(dev.verdict_request(case,()))>8192: raise ValueError('Oversized base '+tid)
            cases.append(case)
    write_jsonl(PLAN,cases)
    write_json(DEST/'freeze.json',dict(cases=N,groups=len({c['group_id'] for c in cases}),
        train_only=True,model_tag=dev.TAG,plan_sha256=sha256_file(PLAN),training_script_sha256=sha256_file(__file__),
        dev_code_sha256=sha256_file(dev.__file__),matched_dev_projections=len(controls),formal_hash=digest(cfg),
        checkpoint=read_json(ROOT/'results/p3_formal_v1/selection.json')['checkpoints'][dev.TAG],
        protocol='Shared compressed initial Top3, 32+12 visible tokens for long steps, same dependency menu (at most 3), 64 source tokens per read, maximum 2 reads. Enumerate every path. Canonically identical final evidence sets share native judgments.',
        mixed_metrics=['one-read sibling outcomes','first action followed by frozen suspicion continuation','same-prefix second-action outcomes','any equal-length two-read outcomes','unique trace and normalized task group counts']))
    print('Frozen',N,'train traces',len({c['group_id'] for c in cases}),'groups;',len(controls),'dev fixtures identical',flush=True)


class Native:
    def __init__(self,host,port,freeze):
        self.host=host;self.freeze=freeze
        self.client=KevSystemOne('http://127.0.0.1:'+str(port),timeout=100)
        cfg=read_json(ROOT/'data/splits/p3_formal_v1_freeze.json')
        self.enc=Encoder(ROOT/cfg['prompt_config']['tokenizer_json'])
        self.path=DEST/(host+'_calls.jsonl')
        self.cache={r['key']:r['answer'] for r in read_jsonl(self.path)} if self.path.exists() else {}
        self.stream=self.path.open('a',encoding='utf8')
    def get(self,c,opened):
        req=dev.verdict_request(c,opened); key=body_hash(req)
        if key not in self.cache:
            n=self.enc.count_request(req)
            if n>8192:raise ValueError((c['trace_id'],opened,n))
            start=time.monotonic()
            resp=self.client.predict(req)
            ident=resp['provenance']['checkpoint_identity']
            assert ident['tag']==dev.TAG and ident['protocol_hash']==self.freeze['formal_hash']
            assert all(ident[k]==v for k,v in self.freeze['checkpoint'].items())
            assert resp['usage']['input_tokens']==n and not resp.get('truncated')
            ans=resp['answers']['decisive_step']
            row=dict(key=key,trace_id=c['trace_id'],opened=list(opened),input_tokens=n,host=self.host,
                     elapsed_ms=round((time.monotonic()-start)*1000,2),answer=ans,response=resp)
            self.stream.write(json.dumps(row,ensure_ascii=False)+'\n');self.stream.flush()
            self.cache[key]=ans
        return key,self.cache[key]


def enumerate_trace(c,native):
    tid=c['trace_id']; _,first=native.get(c,())
    seeds=sorted(first['probabilities'],key=lambda s:(s!=first['choice'],-first['probabilities'][s],dev.tie(tid,s)))[:3]
    nodes=[]
    def visit(opened):
        key,answer=native.get(c,opened)
        options=dev.menu(c,seeds,opened) if len(opened)<dev.HOPS else {}
        a=max(options,key=lambda s:(answer['probabilities'][s],dev.tie(tid,s))) if options else None
        nodes.append(dict(opened=list(opened),choice=answer['choice'],judgment=key,menu=list(options),suspicion_choice=a))
        for sid in options:visit((*opened,sid))
    visit(())
    return dict(trace_id=tid,group_id=c['group_id'],subset=c['subset'],seeds=seeds,host=native.host,nodes=nodes)


def worker(host,card,port,jobs,freeze,total,lock):
    remote=REMOTE.replace('card=7','card='+str(card))
    # The native service takes "dev" as its allowed inference mode. Requests
    # themselves are the frozen training-plan inputs and contain no labels.
    remote_cmd=shlex.join(['python3','-u','-c',"import base64;exec(base64.b64decode('"+base64.b64encode(remote.encode()).decode()+"'))"])
    command=['ssh','-T','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15','-L',
             f'127.0.0.1:{port}:127.0.0.1:8012',host,remote_cmd]
    native=Native(host,port,freeze)
    log=(DEST/(host+'_service.log')).open('a',encoding='utf8')
    child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=log,stderr=log)
    current=None
    try:
        for _ in range(120):
            if child.poll() is not None:raise RuntimeError('Service ended on '+host)
            try:native.client.metadata()
            except OSError:time.sleep(2)
            else:break
        else:raise TimeoutError('Native startup '+host)
        with (DEST/(host+'_trees.jsonl')).open('a',encoding='utf8') as stream:
            while True:
                try:current=jobs.get_nowait()
                except queue.Empty:break
                tree=enumerate_trace(current,native)
                stream.write(json.dumps(tree,ensure_ascii=False)+'\n');stream.flush()
                current=None
                with lock:
                    total[0]+=1
                    if total[0]==1 or total[0]%50==0 or total[0]==N:print(f'{total[0]}/{N} complete',flush=True)
    except Exception as exc:
        if current is not None:jobs.put(current)
        print('worker stopped:',host,repr(exc),flush=True)
    finally:
        native.stream.close()
        if child.poll() is None:
            child.stdin.close()
            try:child.wait(timeout=40)
            except subprocess.TimeoutExpired:child.terminate();child.wait()
        log.close()


def run(hosts):
    freeze=read_json(DEST/'freeze.json')
    assert sha256_file(PLAN)==freeze['plan_sha256'] and sha256_file(dev.__file__)==freeze['dev_code_sha256']
    cases=list(read_jsonl(PLAN)); jobs=queue.Queue()
    done=[r['trace_id'] for p in DEST.glob('*_trees.jsonl') for r in read_jsonl(p)]
    assert len(set(done))==len(done)
    done=set(done)
    # Interleave frameworks and long trajectories across identical checkpoints.
    for c in sorted(cases,key=lambda c:digest(c['trace_id'])):
        if c['trace_id'] not in done:jobs.put(c)
    specs=[h.split(':') for h in hosts]
    total=[len(done)];lock=threading.Lock()
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        workers=[pool.submit(worker,h,int(card),int(port),jobs,freeze,total,lock) for h,card,port in specs]
        for f in workers:f.result()
    if total[0]!=N:raise RuntimeError(f'Incomplete {total[0]}/{N}; restart to resume.')
    files={p.name:sha256_file(p) for pattern in ('*_calls.jsonl','*_trees.jsonl') for p in DEST.glob(pattern)}
    write_json(DEST/'sealed.json',dict(plan_sha256=freeze['plan_sha256'],traces=total[0],files=files))
    print('Predictions sealed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','run'])
    parser.add_argument('hosts',nargs='*',default=[])
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:run(args.hosts or ['lab158:7:18940','lab157:7:18941'])

