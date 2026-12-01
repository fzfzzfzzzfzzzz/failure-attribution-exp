"""Isolated replay of self-contained public Python, compared with recorded tool output."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_execution_witness import base_command,seccomp_bytes,execute,stop_all,ACTIVE,compile_and_run,SELFTEST


BUILTINS={'print','range','len','int','str','list','tuple','enumerate','zip','sum','min','max','abs','sorted','reversed','all','any','bool','dict','round','pow','divmod'}
METHODS={'replace','split','rsplit','strip','lstrip','rstrip','join','startswith','endswith','lower','upper','isdigit','isalpha','isalnum',
         'append','extend','pop','index','count','remove','sort','reverse','copy','get','items','keys','values','setdefault','format'}
BLOCK=re.compile(r'```(?:python|py)\s*\n(.*?)```',re.S|re.I)


def qualification(code):
    reasons=set()
    try:tree=ast.parse(code)
    except SyntaxError:return ['syntax_not_supported']
    defined={n.name for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
    local={n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
    local|={n.arg for n in ast.walk(tree) if isinstance(n,ast.arg)}
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom,ast.ClassDef,ast.AsyncFunctionDef,ast.Await,ast.With,ast.AsyncWith,ast.Set,ast.SetComp)):
            reasons.add(type(n).__name__)
        if isinstance(n,ast.Constant) and type(n.value) not in (int,str,bool,type(None)):reasons.add('non_integer_literal')
        if isinstance(n,ast.Div):reasons.add('floating_division')
        if isinstance(n,ast.Name):
            if n.id.startswith('__'):reasons.add('dunder_name')
            if isinstance(n.ctx,ast.Load) and n.id not in local|defined|BUILTINS:reasons.add('unbound_or_disallowed_name:'+n.id)
        if isinstance(n,ast.Attribute) and n.attr not in METHODS:reasons.add('attribute:'+n.attr)
        if isinstance(n,ast.Call):
            if isinstance(n.func,ast.Name):
                if n.func.id not in BUILTINS|defined:reasons.add('call:'+n.func.id)
            elif isinstance(n.func,ast.Attribute):
                if n.func.attr not in METHODS:reasons.add('method:'+n.func.attr)
            else:reasons.add('dynamic_callee')
        if isinstance(n,ast.FunctionDef) and n.decorator_list:reasons.add('decorator')
    return sorted(reasons)


def normalize_output(text):return text.replace('\r\n','\n').rstrip('\n')


def exception_name(text):
    matches=re.findall(r'^([A-Za-z_][A-Za-z_0-9]*(?:Error|Exception)):',text,re.M)
    return matches[-1] if matches else None


def prepare(output,trace_id):
    train=set(frozen()['splits']['train'])
    wanted={trace_id} if trace_id else train
    if not wanted<=train:raise ValueError('replay discovery is restricted to training public traces')
    source=ROOT/'data/processed/traces.jsonl';jobs=[];reports=[];rejected=[];hits=[]
    for trace in read_jsonl(source):
        if trace['trace_id'] not in wanted:continue
        key=trace['trace_id'];seen=[]
        for step in trace['steps']:
            content=step['content']
            if re.search(r'Traceback \(most recent call last\)|(?:exitcode|exit code|exit_code)\s*[:=]\s*[1-9]|Execution failed',content,re.I):
                hits.append(dict(trace_id=key,step_id=step['step_id'],agent=step['agent_id'],content_sha256=hashlib.sha256(content.encode()).hexdigest()))
            for i,m in enumerate(BLOCK.finditer(content)):
                code=m[1];h=hashlib.sha256(code.encode()).hexdigest();reasons=qualification(code)
                record=dict(id=f'{key}__{step["step_id"]}__{i}',trace_id=key,step_id=step['step_id'],code=code,code_sha256=h,
                    code_span=[m.start(1),m.end(1)],source_step_sha256=hashlib.sha256(content.encode()).hexdigest())
                seen.append({**record,'qualification_reasons':reasons})
                if reasons:rejected.append(dict(id=record['id'],reasons=reasons))
            if step['agent_id']!='computerterminal':continue
            text=content.removeprefix('[output]\n')
            hashes=set(re.findall(r'tmp_code_([0-9a-f]{64})\.py',text))
            candidates=[r for r in seen if r['code_sha256'] in hashes] if hashes else seen[-1:]
            if len(candidates)!=1:
                reports.append(dict(trace_id=key,step_id=step['step_id'],status='ambiguous_or_unobserved_program',observed=text));continue
            candidate=candidates[0]
            if candidate['qualification_reasons']:
                reports.append(dict(trace_id=key,step_id=step['step_id'],status='unsupported_program',program_id=candidate['id'],observed=text));continue
            if candidate['id'] not in {j['id'] for j in jobs}:jobs.append({k:v for k,v in candidate.items() if k!='qualification_reasons'})
            reports.append(dict(trace_id=key,step_id=step['step_id'],status='pending_replay',program_id=candidate['id'],observed=text,
                binding='recorded_content_hash' if hashes else 'nearest_visible_code_assumption',exception=exception_name(text)))
    plan=dict(partition='train_public_only',selected_trace=trace_id,source={n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_execution_witness.py')},
        public_source_sha256=sha256_file(source),jobs=jobs,reports=reports,rejected=rejected,textual_failure_hits=hits,
        limits=dict(cpu_seconds=2,address_space=536870912,file_bytes=65536,wall_seconds=5,repetitions=2),
        scope='Replay consistency only. No benchmark/reference answers or labels read. Hash-free source binding is a provisional association.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(programs=len(jobs),reports=len(reports),rejected=len(rejected),failure_text_hits=len(hits),sha256=sha256_file(output/'plan.json'))))


def idle_host():
    from run_p2 import gpu_rows
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=10).strip()
    gpus=gpu_rows()
    if processes or not all(int(r[2])>=21000 and int(r[3])<=5 for r in gpus):raise RuntimeError('host has active GPU work')
    return gpus


def replay(code):
    if qualification(code):raise ValueError('program not in audited subset')
    with tempfile.TemporaryDirectory(prefix='p5-python-replay-') as directory:
        work=Path(directory);(work/'program.py').write_text(code,encoding='utf8');(work/'filter.bpf').write_bytes(seccomp_bytes());runs=[]
        with (work/'filter.bpf').open('rb') as policy:
            for i in range(2):
                policy.seek(0)
                cmd=base_command(work,True)+['--seccomp',str(policy.fileno()),'--','/usr/bin/prlimit','--cpu=2','--as=536870912','--fsize=65536','--nofile=32',
                    '--','/usr/bin/python3','-I','-B','/work/program.py']
                runs.append(execute(cmd,work,f'run{i}',timeout=5,pass_fds=(policy.fileno(),)))
        stable=all(runs[0][k]==runs[1][k] for k in ('returncode','stdout','stderr','timed_out'))
        resource_failure=any(r['timed_out'] or r['returncode']<0 or 'MemoryError' in r['stderr'] for r in runs)
        address_output=any(re.search(r'<[^\n]* at 0x[0-9a-fA-F]+>',r['stdout']) for r in runs)
        return dict(runs=runs,repeat_agreement=stable,usable=stable and not resource_failure and not address_output)


def run(plan_path,output,expected):
    if os.uname().machine!='x86_64':raise ValueError('Linux x86_64 required')
    plan=read_json(plan_path)
    if sha256_file(plan_path)!=expected:raise ValueError('plan hash differs')
    for name,h in plan['source'].items():
        if sha256_file(ROOT/'scripts'/name)!=h:raise ValueError('source hash differs')
    def interrupted(sig,_):raise RuntimeError(f'interrupted by {sig}')
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM):signal.signal(sig,interrupted)
    signal.alarm(1200);output.mkdir(parents=True,exist_ok=False);status=dict(status='stopped_with_error',plan_sha256=expected)
    try:
        before=idle_host();time.sleep(4);idle_host();write_json(output/'host_before.json',dict(gpus=before,load=os.getloadavg(),gpu_used_by_experiment=False))
        check=compile_and_run(SELFTEST,['']);write_json(output/'sandbox_selftest.json',check)
        if check['compilation']['returncode'] or not check['runs'] or check['runs'][0]['returncode']:raise RuntimeError('sandbox selftest failed')
        write_json(output/'environment.json',dict(python=subprocess.check_output(['/usr/bin/python3','--version'],text=True).strip(),python_sha256=sha256_file('/usr/bin/python3')))
        rows=[]
        for i,j in enumerate(plan['jobs']):
            idle_host()
            if hashlib.sha256(j['code'].encode()).hexdigest()!=j['code_sha256']:raise ValueError('source program changed')
            result=replay(j['code']);row=dict(id=j['id'],trace_id=j['trace_id'],step_id=j['step_id'],code_sha256=j['code_sha256'],**result)
            rows.append(row);write_json(output/f'program_{i:03d}.json',row);print(f'{i+1}/{len(plan["jobs"])} {j["id"]}',flush=True)
        write_jsonl(output/'observations.jsonl',rows)
        status.update(status='completed_program_execution',prediction_sha256=sha256_file(output/'observations.jsonl'))
    except BaseException as error:
        status['error']=f'{type(error).__name__}: {error}';raise
    finally:
        signal.alarm(0);stop_all();status['own_live_children']=[p.pid for p in ACTIVE if p.poll() is None];write_json(output/'status.json',status)


def compare(plan_path,run,output):
    plan=read_json(plan_path);status=read_json(run/'status.json')
    if status['status']!='completed_program_execution' or status['plan_sha256']!=sha256_file(plan_path) or status['own_live_children']:raise ValueError('replay incomplete')
    if status['prediction_sha256']!=sha256_file(run/'observations.jsonl'):raise ValueError('replay observations changed')
    rows={r['id']:r for r in read_jsonl(run/'observations.jsonl')};results=[]
    for r in plan['reports']:
        match=None;why=r['status']
        if r['status']=='pending_replay':
            actual=rows[r['program_id']]
            if actual['usable']:
                first=actual['runs'][0]
                if r['exception']:
                    match=first['returncode']!=0 and exception_name(first['stderr'])==r['exception'];why='recorded_exception_kind_vs_replay'
                elif first['returncode']==0:
                    match=normalize_output(first['stdout'])==normalize_output(r['observed']);why='recorded_text_vs_stdout_under_source_binding'
                else:why='reported_text_but_replay_did_not_exit_successfully'
            else:why='replay_not_usable'
        results.append({**r,'replay_compatible':match,'comparison_scope':why})
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'comparisons.jsonl',results)
    metrics=dict(programs=len(rows),executions=sum(len(r['runs']) for r in rows.values()),model_calls=0,
        comparable=sum(r['replay_compatible'] is not None for r in results),inconsistent=sum(r['replay_compatible'] is False for r in results),
        program_wall_ms=sum(t['wall_ms'] for r in rows.values() for t in r['runs']),source_sha256=sha256_file(__file__),
        scope='No attribution accuracy scored. A mismatch under nearest-visible-code association is conditional, not proof of a dishonest tool or a unique root cause.')
    write_json(output/'metrics.json',metrics);print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','run','compare'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--trace-id');p.add_argument('--plan',type=Path);p.add_argument('--plan-sha256');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.output,a.trace_id)
    elif a.phase=='run':run(a.plan.resolve(),a.output.resolve(),a.plan_sha256)
    else:compare(a.plan,a.run,a.output)
