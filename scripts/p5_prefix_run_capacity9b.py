"""Run budgeted Qwen direct/thinking diagnostics with owned-process cleanup."""
import argparse
import json
from pathlib import Path
import time
from p3f_common import ROOT, frozen
from fa_exp.io import read_json, write_json, sha256_file, digest
from p2_common import HttpPredictor, decode_step
from fa_exp.security import install_audit_guard, landlock_read_allowlist, system_read_paths
from p2_common import body_hash



class DiagnosticPredictor(HttpPredictor):
    """Preserve completed-but-invalid model outcomes; transport failures still raise."""
    def predict(self,request):
        import urllib.request
        from p2_common import public_parts
        public_parts(request)
        req=urllib.request.Request(self.url+self.endpoint,data=json.dumps(request,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        with self.opener.open(req,timeout=self.timeout) as response:answer=json.load(response)
        if answer.get('valid_output') is False and answer.get('error') in ('no_reasoning_budget','reasoning_did_not_finish_within_budget'):
            return answer
        if answer.get('error'):raise RuntimeError(answer['error'])
        choice=answer['answers']['decisive_step']['choice']
        if choice not in request['questions']['decisive_step']['criteria']:raise ValueError('response outside candidates')
        return answer


def validate(plan):
    if plan.get('predictor') != 'qwen':
        raise ValueError('not a Qwen diagnostic plan')
    if plan['p3_protocol_hash'] != digest(frozen()):
        raise ValueError('protocol differs')
    for name, expected in plan['source'].items():
        if sha256_file(ROOT/'scripts'/name) != expected:
            raise ValueError(f'source differs: {name}')


def verify(response, request, plan):
    if response['model'] != 'qwen3.5-9b':raise ValueError('actual model identity differs')
    if response['provenance']['model_revision'] != plan['qwen_revision']:
        raise ValueError('unexpected Qwen checkpoint')
    if response['provenance']['server_sha256'] != plan['source']['serve_qwen_capacity9b.py']:
        raise ValueError('unexpected Qwen service')
    if response['public_request_sha256'] != body_hash(request):
        raise ValueError('public input differs')
    if response['usage']['input_tokens'] > plan['budget'] or response['usage']['generated_tokens'] > 1024 or response['usage']['conditioned_input_tokens'] > plan['budget']:
        raise ValueError('generation/input budget exceeded')
    if not response['measurement']['isolation'].startswith('landlock_abi_'):
        raise ValueError('Qwen service is not label-isolated')
    if response['valid_output']:
        choice = decode_step(response['selected_text'],request['questions']['decisive_step']['criteria'])
        if choice != response['answers']['decisive_step']['choice'] or set(response['answers']['decisive_step']['probabilities']) != set(request['questions']['decisive_step']['criteria']):
            raise ValueError('invalid answer')
    elif response['answers']['decisive_step'] is not None:
        raise ValueError('invalid reasoning may not produce an answer')
    if response['mode'] != request['model'].split(':')[-1]:raise ValueError('readout mode differs')
    if response['mode']=='think' and response['valid_output']:
        if set(response['readouts'])!={'0','128','512','1024'}:raise ValueError('checkpoint set differs')
        for r in response['readouts'].values():
            if r['conditioned_input_tokens']>plan['budget']:raise ValueError('prefix readout exceeds budget')
            if set(r['answer']['probabilities'])!=set(request['questions']['decisive_step']['criteria']):raise ValueError('checkpoint candidates changed')
        if response['readouts']['1024']['answer']!=response['answers']['decisive_step']:raise ValueError('primary checkpoint changed')


def worker(plan_path, output, port):
    plan=read_json(plan_path)
    validate(plan)
    install_audit_guard(ROOT)
    isolation=landlock_read_allowlist(system_read_paths()+[ROOT/'src', ROOT/'scripts', ROOT/'.cache/huggingface',plan_path,output],required=True)
    client=DiagnosticPredictor(f'http://127.0.0.1:{port}', '/v1/p2/qwen', timeout=240)
    warm_request=dict(model='qwen3.5-9b:direct',state='The worker returns two items when asked for three.',questions={
        'decisive_step':dict(type='choice',instructions='Select the step causing failure.',criteria={'s1':'Request three','s2':'Return two'})})
    warm=client.predict(warm_request)
    verify(warm, warm_request, plan)
    if not warm['valid_output']:raise ValueError('direct interface smoke failed')
    write_json(output/'warmup.json',dict(response=warm,isolation=isolation))
    think_warm={**warm_request,'model':'qwen3.5-9b:think'}
    warm=client.predict(think_warm);verify(warm,think_warm,plan)
    write_json(output/'warmup_think.json',dict(response=warm,isolation=isolation))
    if not warm['valid_output']:raise ValueError('thinking interface smoke did not finish')
    with (output/'predictions.jsonl').open('x',encoding='utf8') as stream:
        for i,case in enumerate(plan['cases']):
            response,elapsed=None,0
            if case['request']:
                if body_hash(case['request'])!=case['request_sha256']:
                    raise ValueError('request changed')
                start=time.perf_counter_ns()
                response=client.predict(case['request'])
                elapsed=(time.perf_counter_ns()-start)/1e6
                verify(response, case['request'], plan)
                if response['prompt_sha256']!=case['prompt_sha256']:
                    raise ValueError('audited chat prompt changed')
                if response['usage']['input_tokens']!=case['input_tokens'] or case['input_tokens']>plan['budget']:
                    raise ValueError('input budget differs')
            stream.write(json.dumps(dict(trace_id=case['trace_id'],response=response,latency_ms=elapsed))+'\n')
            stream.flush()
            print(f"{i+1}/{len(plan['cases'])} {case['trace_id']}",flush=True)


def supervise(plan_path, output, expected_sha):
    import fcntl
    import os
    import signal
    import socket
    import subprocess
    import sys
    from p3f_run import utc, foreign_gpu_pids
    from run_p2 import children, gpu_rows, spawn, terminate_own_children

    plan = read_json(plan_path)
    validate(plan)
    if sha256_file(plan_path) != expected_sha:
        raise ValueError("public plan hash differs")
    if sha256_file(ROOT / "models/qwen_capacity9b_manifest.json") != plan["qwen_manifest_sha256"]:
        raise ValueError("pinned capacity model manifest differs")
    output.mkdir(parents=True, exist_ok=False)
    port = 8010
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "8", "PYTHONUNBUFFERED": "1"}
    status = dict(status="stopped_with_error", plan_sha256=expected_sha, split=plan["split"])

    def stop(sig, _frame):
        raise SystemExit(f"supervisor received signal {sig}")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(14400)
    try:
        with (ROOT / ".cache/p2_gpu0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for i in range(2):
                processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                    "--format=csv,noheader"], text=True, timeout=10).strip()
                gpus = gpu_rows()
                if processes or not all(int(row[2]) >= 21000 and int(row[3]) <= 5 for row in gpus):
                    raise RuntimeError("host has active GPU work")
                if i == 0:
                    time.sleep(4)
            uuid = next(row[1] for row in gpus if row[0] == "0")
            with socket.socket() as check:
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                check.bind(("127.0.0.1", port))
            write_json(output / "gpu_before.json", dict(utc=utc(), gpus=gpus))
            try:
                with (output / "server.log").open("x") as server_log, (output / "worker.log").open("x") as worker_log:
                    service = spawn([sys.executable, "scripts/serve_qwen_capacity9b.py", "--port", str(port)],
                                    env=env, stdout=server_log, stderr=subprocess.STDOUT)
                    client = DiagnosticPredictor(f"http://127.0.0.1:{port}", "/v1/p2/qwen")
                    deadline = time.monotonic() + 400
                    while True:
                        if foreign_gpu_pids('') or service.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError("model failed to start or host acquired foreign GPU work")
                        try:
                            client.metadata()
                            break
                        except OSError:
                            time.sleep(2)
                    child = spawn([sys.executable, str(Path(__file__).resolve()), "worker", "--plan", str(plan_path),
                                   "--output", str(output), "--port", str(port)], env=env,
                                  stdout=worker_log, stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        if foreign_gpu_pids('') or service.poll() is not None:
                            raise RuntimeError("model stopped or host acquired foreign GPU work")
                        time.sleep(2)
                    if child.returncode:
                        raise RuntimeError("worker failed; see worker.log")
            finally:
                terminate_own_children()
        status.update(status="completed_model_calls", prediction_sha256=sha256_file(output / "predictions.jsonl"))
    except BaseException as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.alarm(0)
        status.update(utc=utc(), own_live_children=[child.pid for child in children if child.poll() is None])
        write_json(output / "status.json", status)
        write_json(output / "gpu_after.json", dict(utc=utc(), gpus=gpu_rows(), own_live_children=status["own_live_children"]))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('run','worker'))
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plan-sha256')
    parser.add_argument('--port',type=int)
    args=parser.parse_args()
    if args.phase=='run': supervise(args.plan.resolve(),args.output.resolve(),args.plan_sha256)
    else: worker(args.plan.resolve(),args.output.resolve(),args.port)
