"""Extract and sandbox recorded C++ programs; never include reference outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import tempfile
import time

from p3f_common import ROOT
from fa_exp.io import read_json, write_json, write_jsonl, sha256_file, digest
from p5_graph import STATE_BOUNDARY


def prepare(output):
    paths=[ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json',
           ROOT/'results/p5_origin_validation_v1/remaining_dev_inputs/public_cases.json']
    public=read_json(paths[0])['cases']+read_json(paths[1])
    jobs=[]; supported=[]
    for case in public:
        if case['fixed_route']!='review': continue
        task=case['request']['state'].split(STATE_BOUNDARY)[0]
        examples=re.findall(r'(?:#{1,6}\s*)?Input[^\n]*\n\s*```[^\n]*\n(.*?)```',task,re.S|re.I)
        if not examples: continue
        count=0
        for step in case['raw_steps']:
            codes=re.findall(r'```(?:cpp|c\+\+|cxx)\s*\n(.*?)```',step['text'],re.S|re.I)
            for block,code in enumerate(codes):
                if not re.search(r'\bmain\s*\(',code): continue
                count+=1
                jobs.append(dict(id=f'{case["trace_id"]}__{step["step_id"]}__{block}',
                                 trace_id=case['trace_id'],group_id=case['group_id'],step_id=step['step_id'],
                                 code=code,code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                                 inputs=examples,input_sha256=[hashlib.sha256(s.encode()).hexdigest() for s in examples]))
        if count:supported.append(dict(trace_id=case['trace_id'],group_id=case['group_id'],programs=count))
    plan=dict(jobs=jobs,supported=supported,source_sha256=sha256_file(__file__),
              parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in paths},
              scope='Public recorded C++ programs and task-provided example stdin only; no expected stdout or attribution labels.',
              limits=dict(compile_cpu_seconds=10,run_cpu_seconds=2,memory_bytes=536870912,run_file_bytes=65536))
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    print(json.dumps(dict(programs=len(jobs),traces=len(supported),task_groups=len({j['group_id'] for j in jobs}),sha256=sha256_file(output/'plan.json'))))


def seccomp_bytes():
    # Linux x86_64 seccomp-bpf: reject alternate ABI and process/network escape primitives.
    instructions=[(0x20,0,0,4),(0x15,1,0,0xc000003e),(0x06,0,0,0x80000000),
                  (0x20,0,0,0),(0x35,0,1,0x40000000),(0x06,0,0,0x50001)]
    for number in (41,56,57,58,62,101,165,166,200,234,248,249,250,272,308,310,311,321,323,435):
        instructions += [(0x15,0,1,number),(0x06,0,0,0x50001)]
    instructions.append((0x06,0,0,0x7fff0000))
    return b''.join(struct.pack('HBBI',*i) for i in instructions)


def base_command(work,readonly):
    cmd=['bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv','--cap-drop','ALL',
         '--ro-bind','/usr','/usr','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64',
         '--proc','/proc','--dev','/dev','--tmpfs','/tmp',
         '--ro-bind' if readonly else '--bind',str(work),'/work','--chdir','/work',
         '--setenv','PATH','/usr/bin','--setenv','LC_ALL','C']
    return cmd


ACTIVE=set()


def stop_all():
    for process in list(ACTIVE):
        if process.poll() is None:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        process.wait(timeout=5)
        ACTIVE.discard(process)


def execute(command,work,name,stdin='',timeout=8,pass_fds=()):
    start=time.perf_counter()
    timed_out=False
    with (work/f'{name}.stdout').open('wb') as out, (work/f'{name}.stderr').open('wb') as err:
        process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=out,stderr=err,
                                 start_new_session=True,pass_fds=pass_fds)
        ACTIVE.add(process)
        try:
            process.communicate(stdin.encode(),timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out=True;os.killpg(process.pid,signal.SIGKILL);process.communicate(timeout=5)
        finally:
            if process.poll() is None:os.killpg(process.pid,signal.SIGKILL)
            process.wait(timeout=5);ACTIVE.discard(process)
    return dict(returncode=process.returncode,timed_out=timed_out,wall_ms=(time.perf_counter()-start)*1000,
                stdout=(work/f'{name}.stdout').read_bytes()[:65536].decode(errors='replace'),
                stderr=(work/f'{name}.stderr').read_bytes()[:65536].decode(errors='replace'))


def compile_and_run(code,inputs):
    with tempfile.TemporaryDirectory(prefix='p5-witness-') as directory:
        work=Path(directory);(work/'main.cpp').write_text(code,encoding='utf8')
        compile_cmd=base_command(work,False)+['--','/usr/bin/prlimit','--cpu=10','--as=536870912',
            '--fsize=8388608','--nofile=64','--','/usr/bin/g++','-std=c++17','-O0','-pipe','/work/main.cpp','-o','/work/program']
        compilation=execute(compile_cmd,work,'compile',timeout=20)
        if compilation['returncode']!=0:
            return dict(compilation=compilation,runs=[])
        executable_sha256=sha256_file(work/'program')
        (work/'filter.bpf').write_bytes(seccomp_bytes())
        runs=[]
        with (work/'filter.bpf').open('rb') as policy:
            for i,stdin in enumerate(inputs):
                policy.seek(0)
                command=base_command(work,True)+['--seccomp',str(policy.fileno()),'--','/usr/bin/prlimit',
                    '--cpu=2','--as=536870912','--fsize=65536','--nofile=32','--','/work/program']
                runs.append(execute(command,work,f'run{i}',stdin,timeout=5,pass_fds=(policy.fileno(),)))
        return dict(compilation=compilation,runs=runs,executable_sha256=executable_sha256)


SELFTEST=r'''
#include <iostream>
#include <unistd.h>
#include <sys/socket.h>
#include <cerrno>
int main() {
    errno=0; int child=fork(); int fork_error=errno;
    if(child==0) _exit(7);
    errno=0; int sock=socket(AF_INET,SOCK_STREAM,0); int socket_error=errno;
    std::cout << "fork=" << child << ",errno=" << fork_error << "\n"
              << "socket=" << sock << ",errno=" << socket_error << "\n"
              << "home_visible=" << (access("/home",F_OK)==0) << "\n";
    return child==-1 && fork_error==EPERM && sock==-1 && socket_error==EPERM && access("/home",F_OK)!=0 ? 0 : 9;
}
'''


def run(plan_path,output,expected):
    if os.uname().machine!='x86_64':raise ValueError('seccomp filter requires Linux x86_64')
    plan=read_json(plan_path)
    if sha256_file(plan_path)!=expected or sha256_file(__file__)!=plan['source_sha256']:raise ValueError('frozen input differs')
    def interrupted(signum,_):raise RuntimeError(f'interrupted by {signum}')
    for signum in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(signum,interrupted)
    output.mkdir(parents=True,exist_ok=False)
    status=dict(status='stopped_with_error',plan_sha256=expected)
    try:
        check=compile_and_run(SELFTEST,['']);write_json(output/'sandbox_selftest.json',check)
        if check['compilation']['returncode']!=0 or not check['runs'] or check['runs'][0]['returncode']!=0:
            raise RuntimeError('sandbox isolation self-test failed')
        rows=[]
        for i,job in enumerate(plan['jobs']):
            if hashlib.sha256(job['code'].encode()).hexdigest()!=job['code_sha256']:
                raise ValueError('code differs')
            if [hashlib.sha256(s.encode()).hexdigest() for s in job['inputs']]!=job['input_sha256']:
                raise ValueError('stdin differs')
            result=compile_and_run(job['code'],job['inputs'])
            rows.append(dict(id=job['id'],trace_id=job['trace_id'],step_id=job['step_id'],
                             code_sha256=job['code_sha256'],input_sha256=job['input_sha256'],**result))
            write_json(output/f'program_{i:03d}.json',rows[-1])
            print(f'{i+1}/{len(plan["jobs"])} {job["id"]}',flush=True)
        write_jsonl(output/'observations.jsonl',rows)
        status.update(status='completed_program_execution',prediction_sha256=sha256_file(output/'observations.jsonl'))
    except BaseException as error:
        status['error']=f'{type(error).__name__}: {error}'
        raise
    finally:
        stop_all();status['own_live_children']=[];write_json(output/'status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','run'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--plan-sha256')
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.output)
    else:run(a.plan.resolve(),a.output.resolve(),a.plan_sha256)
