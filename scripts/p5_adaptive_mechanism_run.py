"""Actual interleaved full/adaptive inference on frozen public mechanism requests."""
import argparse
import json
from pathlib import Path
import time
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, write_json, sha256_file
from fa_exp.models.kev import KevSystemOne
from fa_exp.security import install_audit_guard, landlock_read_allowlist, system_read_paths
from p2_common import body_hash
from p5_fixed_requests import validate
from p5_edge_pilot import verify_response
from p5_identity_survival import accepted
from p5_literal_value_control import as_requirement
from p5_operation_span_parser import current_body, aggregate
from p5_explicit_unobserved_guard import unobserved
from p5_query_synergy_control import replay
from p5_property_ownership_v2 import ownership_worlds
from p5_repair_prior_projection import select


class LazyRow:
    def __init__(self,kind,property_index,length,reader):
        self.kind=kind;self.q=property_index;self.length=length;self.reader=reader
    def __len__(self):return self.length
    def __getitem__(self,index):
        if not isinstance(index,int) or not 0<=index<self.length:raise IndexError(index)
        return self.reader(self.kind,self.q,index if self.kind=='value' else index+1)


def worker(plan_path,output,port):
    plan=read_json(plan_path);validate(plan)
    install_audit_guard(ROOT)
    isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src',ROOT/'scripts',ROOT/'.cache/huggingface',plan_path,output],required=True)
    client=KevSystemOne(f'http://127.0.0.1:{port}',timeout=90)
    warm=client.predict(dict(model='kev-4b',state='The worker returns two items when asked for three.',questions={
        'step':dict(type='choice',instructions='Select the step causing failure.',criteria={'s1':'Request three','s2':'Return two'})}))
    verify_response(warm,plan,'p3');write_json(output/'warmup.json',dict(response=warm,isolation=isolation))
    cases={c['trace_id']:c for c in plan['cases']};totals={arm:dict(model_calls=0,episodes=0,wall_ms=0.) for arm in ('full','adaptive')}
    with (output/'predictions.jsonl').open('x',encoding='utf8') as stream:
        for index,record in enumerate(plan['records']):
            key=record['trace_id'];length=record['length'];p=len(record['fields']);arms={}
            order=('full','adaptive') if index%2==0 else ('adaptive','full')
            for arm in order:
                calls=[];cache={};start=time.perf_counter_ns()
                def predict(case):
                    if body_hash(case['request'])!=case['request_sha256']:raise ValueError('request changed')
                    begin=time.perf_counter_ns();response=client.predict(case['request']);elapsed=(time.perf_counter_ns()-begin)/1e6
                    verify_response(response,plan,'p3')
                    if response['usage']['input_tokens']!=case['input_tokens'] or case['input_tokens']>plan['budget']:raise ValueError('input budget changed')
                    return response,elapsed
                rootcase=cases[key+'__root'];rootresponse,elapsed=predict(rootcase);prior=rootresponse['answers']['source']
                calls.append(dict(case_id=rootcase['trace_id'],kind='root',request_sha256=rootcase['request_sha256'],response=rootresponse,latency_ms=elapsed))
                def read(kind,q,t):
                    query=(kind,q,t)
                    if query in cache:return cache[query]
                    cid=f'{key}__{ "value" if kind=="value" else "span" }__c{q+1}__s{t+1:04d}';case=cases[cid]
                    guard=unobserved(current_body(case['request']['state'],f's{t+1:04d}')) if kind=='value' else None
                    response=None;elapsed=0.;answer=None
                    if guard:value='unclear'
                    elif case['request'] is None:value='unknown'
                    else:
                        response,elapsed=predict(case)
                        answer=as_requirement(response['answers']['property_value'],record['fields'][q]['required']) if kind=='value' else aggregate(response['answers']['phrase'],case['mapped_spans'])
                        value=accepted(answer)
                        if kind=='operation' and value=='unclear':value='unknown'
                    calls.append(dict(case_id=cid,kind=kind,property=f'c{q+1}',step_id=f's{t+1:04d}',
                        request_sha256=case['request_sha256'],response=response,latency_ms=elapsed,
                        accepted_value=value,mapped_answer=answer,availability_guard=guard))
                    cache[query]=value;return value
                if arm=='adaptive':
                    values=[LazyRow('value',q,length,read) for q in range(p)]
                    operations=[LazyRow('operation',q,length-1,read) for q in range(p)]
                    inference=replay(values,operations,prior['probabilities'],'source_then_world')
                    chosen=inference['choice']
                else:
                    values=[[read('value',q,t) for t in range(length)] for q in range(p)]
                    operations=[[read('operation',q,t) for t in range(1,length)] for q in range(p)]
                    _,inference=ownership_worlds(values,operations)
                    chosen=select(inference['possible_earliest_repairs'],prior['probabilities'])
                wall=(time.perf_counter_ns()-start)/1e6;actual=sum(c['response'] is not None for c in calls)
                arms[arm]=dict(choice=chosen,prior=prior,inference=inference,calls=calls,actual_model_calls=actual,
                    wall_ms=wall,model_http_sum_ms=sum(c['latency_ms'] for c in calls),
                    peak_allocated_mib=max(c['response']['measurement']['peak_vram_mb'] for c in calls if c['response']))
                totals[arm]['model_calls']+=actual;totals[arm]['episodes']+=1;totals[arm]['wall_ms']+=wall
                print(f'{index+1}/{len(plan["records"])} {key} {arm} calls={actual} wall_ms={wall:.3f}',flush=True)
            stream.write(json.dumps(dict(trace_id=key,arm_order=order,arms=arms))+'\n');stream.flush()
    write_json(output/'measurement_summary.json',dict(totals=totals,actual_model_calls=sum(v['model_calls'] for v in totals.values()),
        warmup_calls_excluded=1,isolation=isolation))


def supervise(plan_path,output,expected_sha):
    import fcntl
    import os
    import signal
    import socket
    import subprocess
    import sys
    from p3f_run import utc,foreign_gpu_pids
    from run_p2 import children,gpu_rows,spawn,terminate_own_children
    plan=read_json(plan_path);validate(plan)
    if sha256_file(plan_path)!=expected_sha:raise ValueError('public plan hash differs')
    output.mkdir(parents=True,exist_ok=False);port=frozen()['config']['service_port']
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'8','PYTHONUNBUFFERED':'1'}
    status=dict(status='stopped_with_error',plan_sha256=expected_sha,split=plan['split'])
    def stop(sig,_):raise SystemExit(f'supervisor received signal {sig}')
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM):signal.signal(sig,stop)
    signal.alarm(7200)
    try:
        with (ROOT/'.cache/p2_gpu0.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for i in range(2):
                processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=10).strip()
                gpus=gpu_rows()
                if processes or not all(int(r[2])>=21000 and int(r[3])<=5 for r in gpus):raise RuntimeError('host has active GPU work')
                if i==0:time.sleep(4)
            with socket.socket() as check:
                check.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);check.bind(('127.0.0.1',port))
            write_json(output/'gpu_before.json',dict(utc=utc(),gpus=gpus))
            try:
                with (output/'server.log').open('x') as server_log,(output/'worker.log').open('x') as worker_log:
                    service=spawn([sys.executable,'scripts/p3f_serve.py','--tag',plan['tag'],'--split','dev'],env=env,stdout=server_log,stderr=subprocess.STDOUT)
                    client=KevSystemOne(f'http://127.0.0.1:{port}');deadline=time.monotonic()+400
                    while True:
                        if foreign_gpu_pids('') or service.poll() is not None or time.monotonic()>deadline:raise RuntimeError('model failed to start or host acquired foreign GPU work')
                        try:client.metadata();break
                        except OSError:time.sleep(2)
                    child=spawn([sys.executable,str(Path(__file__).resolve()),'worker','--plan',str(plan_path),'--output',str(output),'--port',str(port)],env=env,stdout=worker_log,stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        if foreign_gpu_pids('') or service.poll() is not None:raise RuntimeError('model stopped or host acquired foreign GPU work')
                        time.sleep(2)
                    if child.returncode:raise RuntimeError('worker failed; see worker.log')
            finally:terminate_own_children()
        summary=read_json(output/'measurement_summary.json')
        status.update(status='completed_model_calls',prediction_sha256=sha256_file(output/'predictions.jsonl'),actual_model_calls=summary['actual_model_calls'])
    except BaseException as exc:
        status['error']=f'{type(exc).__name__}: {exc}';raise
    finally:
        signal.alarm(0);status.update(utc=utc(),own_live_children=[c.pid for c in children if c.poll() is None])
        write_json(output/'status.json',status);write_json(output/'gpu_after.json',dict(utc=utc(),gpus=gpu_rows(),own_live_children=status['own_live_children']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('run','worker'));p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--plan-sha256');p.add_argument('--port',type=int)
    a=p.parse_args()
    if a.phase=='run':supervise(a.plan.resolve(),a.output.resolve(),a.plan_sha256)
    else:worker(a.plan.resolve(),a.output.resolve(),a.port)
