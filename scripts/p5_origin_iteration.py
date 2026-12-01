"""Frozen-context origin judgments and replacement ablations."""

import argparse
from collections import Counter
from pathlib import Path
import json
import time

from p3f_common import ROOT, OUT, frozen
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from fa_exp.models.kev import KevSystemOne
from fa_exp.prompts.build import Encoder
from fa_exp.eval.score import score_pair
from fa_exp.security import install_audit_guard, landlock_read_allowlist, system_read_paths
from p2_common import body_hash, public_actor
from p5_context_pilot import sealed_run
from p5_path_evidence_pilot import source_hashes as previous_hashes
from p5_edge_pilot import verify_response, percentile
from p5_replacement_rules import replacements


PRIOR = ROOT / 'results/p5_path_evidence_v1'
LABELS = {
    'introduced': 'The challenger adds a distinct consequential error absent from its upstream inputs, even if it also fixes or repeats another error.',
    'propagated': 'The consequential error at the challenger was already present upstream and is carried forward without a distinct new error.',
    'corrected': 'The challenger actually corrects the relevant upstream error and no distinct consequential error is demonstrated at this step.',
    'unclear': 'The supplied evidence cannot establish whether the challenger introduces, propagates or corrects the consequential error.',
}
METHODS = ('p3_kev', 'excerpt_review', 'original', 'margin_only', 'positive_origin', 'propagation_veto')


def source_hashes():
    return {**previous_hashes(), Path(__file__).name: sha256_file(__file__),
            'p5_replacement_rules.py': sha256_file(ROOT / 'scripts/p5_replacement_rules.py')}


def validate(plan):
    if plan['source'] != source_hashes() or plan['p3_protocol_hash'] != digest(frozen()):
        raise ValueError('source or protocol changed')


def prepare(output):
    path = PRIOR / 'dev_inputs/plan.json'
    old = read_json(path)
    status, rows = sealed_run(PRIOR / 'dev_run')
    if old['source'] != previous_hashes() or status['plan_sha256'] != sha256_file(path):
        raise ValueError('prior public inputs differ')
    encoder = Encoder(ROOT / frozen()['prompt_config']['tokenizer_json'])
    cases = []
    for case in old['cases']:
        row = rows[case['trace_id']]
        base_answer = row['response']['answers']['decisive_step']
        base = base_answer['choice']
        decisions = dict(p3_kev=base, excerpt_review=row['methods']['excerpt_review']['pred_step_id'],
                         original=base, margin_only=base)
        request = None
        if row['route'] == 'review':
            call = row['review_calls'][row['review_call_source']['path_review']]
            selected, _ = replacements(base_answer, call['response']['answers']['decisive_step'])
            decisions.update(original=selected['original'], margin_only=selected['margin_only'])
            if selected['margin_only'] != base:
                instruction = (
                    f"Assess challenger step {selected['margin_only']} relative to all its preceding observed inputs. "
                    f"The current attribution is {base}. Determine whether the challenger introduces a distinct "
                    "consequential error, merely carries forward an upstream error, actually corrects it, or has "
                    "insufficient evidence. Follow the observed dependency paths. Distinguish a correction of one "
                    "error followed by a different new error. Use only the supplied observations.")
                request = dict(model='kev-4b', state=call['request']['state'], questions={
                    'error_origin': dict(type='choice', instructions=instruction, criteria=LABELS)})
                if encoder.count_request(request) > 4096:
                    raise ValueError('origin question exceeds the frozen budget')
        cases.append(dict(trace_id=case['trace_id'], headers=case['headers'], route=row['route'],
                          candidate_pool=case['fixed_pools']['union'], decisions=decisions, request=request,
                          request_sha256=body_hash(request) if request else None,
                          input_tokens=encoder.count_request(request) if request else 0,
                          baseline_latency_ms={m: row['methods'][m]['latency_ms'] for m in ('p3_kev','excerpt_review','path_review')}))
    plan = dict(split='dev', tag=old['tag'], checkpoint=old['checkpoint'], source=source_hashes(),
                p3_protocol_hash=old['p3_protocol_hash'], cases=cases, budget=4096,
                accept_probability=.55, accept_margin=.15, inherited_plan_sha256=status['plan_sha256'],
                inherited_prediction_sha256=status['prediction_sha256'])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'plan.json', plan)
    print(json.dumps(dict(n=len(cases), calls=sum(bool(c['request']) for c in cases), sha256=sha256_file(output/'plan.json'))))


def worker(plan_path, output, port):
    plan = read_json(plan_path)
    validate(plan)
    install_audit_guard(ROOT)
    isolation = landlock_read_allowlist(system_read_paths() + [ROOT/'src', ROOT/'scripts',
        ROOT/'.cache/huggingface', plan_path, output], required=True)
    client = KevSystemOne(f'http://127.0.0.1:{port}', timeout=90)
    warm = client.predict(dict(model='kev-4b', state='The worker returned two items when asked for three.',
        questions={'step': dict(type='choice', instructions='Select the step causing failure.',
                               criteria={'s1':'Request for three items','s2':'Return of two items'})}))
    verify_response(warm, plan, 'p3')
    write_json(output/'warmup.json', dict(response=warm, isolation=isolation))
    with (output/'predictions.jsonl').open('x', encoding='utf8') as stream:
        for i, case in enumerate(plan['cases']):
            result, elapsed = None, 0
            if case['request']:
                if body_hash(case['request']) != case['request_sha256']:
                    raise ValueError('frozen request changed')
                start = time.perf_counter_ns()
                result = client.predict(case['request'])
                elapsed = (time.perf_counter_ns()-start)/1e6
                verify_response(result, plan, 'p3')
                if result['usage']['input_tokens'] != case['input_tokens']:
                    raise ValueError('token accounting differs')
            stream.write(json.dumps(dict(trace_id=case['trace_id'], response=result, latency_ms=elapsed))+'\n')
            stream.flush()
            print(f"{i+1}/{len(plan['cases'])} {case['trace_id']}", flush=True)


def score(plan_path, output):
    plan = read_json(plan_path)
    validate(plan)
    status, rows = sealed_run(output)
    if status['plan_sha256'] != sha256_file(plan_path) or list(rows) != [c['trace_id'] for c in plan['cases']]:
        raise ValueError('sealed predictions differ')
    decisions = []
    for case in plan['cases']:
        key = case['trace_id']
        selected = case['decisions'].copy()
        base, challenger = selected['p3_kev'], selected['margin_only']
        answer, accepted = None, False
        if rows[key]['response']:
            answer = rows[key]['response']['answers']['error_origin']
            probs = sorted(answer['probabilities'].values(), reverse=True)
            accepted = probs[0] >= .55 and probs[0]-probs[1] >= .15
        selected['positive_origin'] = challenger if accepted and answer['choice']=='introduced' else base
        selected['propagation_veto'] = base if accepted and answer['choice'] in ('propagated','corrected') else challenger
        decisions.append(dict(trace_id=key, selected=selected, judgment=answer, accepted=accepted,
                              added_latency_ms=rows[key]['latency_ms']))
    labels = {r['trace_id']:r for r in read_jsonl(OUT/'evaluation'/plan['tag']/'dev'/'scored_predictions.jsonl')}
    scored, metrics = [], {}
    for case, row in zip(plan['cases'], decisions, strict=True):
        actors={h['step_id']:public_actor(h['agent_id']) for h in case['headers']}
        results={}
        for name, step in row['selected'].items():
            pred=dict(pred_step_id=step, pred_agent_id=actors[step], valid_output=True)
            results[name]=dict(**pred,**score_pair(pred, labels[row['trace_id']]))
        scored.append(dict(**row, methods=results))
    for method in METHODS:
        step=sum(r['methods'][method]['step_correct'] for r in scored)
        joint=sum(r['methods'][method]['joint_correct'] for r in scored)
        replacements=sum(r['selected'][method]!=r['selected']['p3_kev'] for r in scored)
        harm=sum(r['methods']['p3_kev']['step_correct'] and not r['methods'][method]['step_correct'] for r in scored)
        rescue=sum(not r['methods']['p3_kev']['step_correct'] and r['methods'][method]['step_correct'] for r in scored)
        wrong=sum(r['selected'][method]!=r['selected']['p3_kev'] and not r['methods'][method]['step_correct'] for r in scored)
        metrics[method]=dict(n=len(scored), step=step, joint=joint, replacements=replacements,
                             wrong_replacements=wrong, harmed=harm, rescued=rescue)
    eligible=[m for m in ('positive_origin','propagation_veto') if all(
        metrics[m]['step']>metrics[b]['step'] and metrics[m]['joint']>=metrics[b]['joint']
        for b in ('p3_kev','excerpt_review','margin_only'))]
    write_json(output/'metrics.json', dict(metrics=metrics, eligible=eligible, plan_sha256=status['plan_sha256'],
                                         prediction_sha256=status['prediction_sha256']))
    write_jsonl(output/'scored_predictions.jsonl',scored)
    print(json.dumps(dict(metrics=metrics, eligible=eligible),indent=2))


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
    output.mkdir(parents=True, exist_ok=False)
    port = frozen()["config"]["service_port"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "8", "PYTHONUNBUFFERED": "1"}
    status = dict(status="stopped_with_error", plan_sha256=expected_sha, split=plan["split"])

    def stop(sig, _frame):
        raise SystemExit(f"supervisor received signal {sig}")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(1800 if plan["split"] == "dev" else 7200)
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
                    service = spawn([sys.executable, "scripts/p3f_serve.py", "--tag", plan["tag"], "--split", "dev"],
                                    env=env, stdout=server_log, stderr=subprocess.STDOUT)
                    client = KevSystemOne(f"http://127.0.0.1:{port}")
                    deadline = time.monotonic() + 400
                    while True:
                        if foreign_gpu_pids(uuid) or service.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError("model failed to start or GPU 0 became occupied")
                        try:
                            client.metadata()
                            break
                        except OSError:
                            time.sleep(2)
                    child = spawn([sys.executable, str(Path(__file__).resolve()), "worker", "--plan", str(plan_path),
                                   "--output", str(output), "--port", str(port)], env=env,
                                  stdout=worker_log, stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        if foreign_gpu_pids(uuid) or service.poll() is not None:
                            raise RuntimeError("model stopped or GPU 0 became occupied")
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
    parser.add_argument('phase', choices=('prepare','run','worker','score'))
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plan-sha256')
    parser.add_argument('--port',type=int)
    args=parser.parse_args()
    if args.phase=='prepare': prepare(args.output.resolve())
    elif args.phase=='run': supervise(args.plan.resolve(),args.output.resolve(),args.plan_sha256)
    elif args.phase=='worker': worker(args.plan.resolve(),args.output.resolve(),args.port)
    else: score(args.plan.resolve(),args.output.resolve())
