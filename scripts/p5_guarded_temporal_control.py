"""Reuse the already measured temporal readers with the existing unclear veto."""
import argparse
import json
from pathlib import Path
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from p3f_common import ROOT
from p5_context_pilot import sealed_run
from p5_fixed_requests import validate as nv
from p5_prefix_run import validate as qv

NATIVE=ROOT/'results/p5_temporal_binding_v1'
QWEN=ROOT/'results/p5_prefix_v1'
PRIMARY='native_unclear_guard'
GATE=dict(correct=27,target=9,false_target=1,native_correct_regressions=1,thinking_correct_regressions=1)


def sources():
    return {Path(__file__).name:sha256_file(__file__)}


def prepare(root):
    np=read_json(NATIVE/'inputs/plan.json');nv(np)
    qp=read_json(QWEN/'inputs/plan.json');qv(qp)
    ns,native=sealed_run(NATIVE/'run');qs,qwen=sealed_run(QWEN/'run')
    if ns['plan_sha256']!=sha256_file(NATIVE/'inputs/plan.json') or qs['plan_sha256']!=sha256_file(QWEN/'inputs/plan.json'):
        raise ValueError('parent execution seal differs')
    by={c['original_id']:c for c in qp['cases'] if c['kind']=='binding' and c['mode']=='think'}
    pending=[]
    for c in np['cases']:
        key=c['trace_id'];paired=by[key]
        if paired['request']['state']!=c['request']['state'] or paired['request']['questions']['decisive_step']!=c['request']['questions']['binding']:
            raise ValueError('public temporal question/state parity differs')
        n=native[key]['response']['answers']['binding'];qr=qwen[paired['trace_id']]['response']
        q=qr['answers']['decisive_step'] if qr['valid_output'] else None
        thought=q['choice'] if q else 'unclear'
        pending.append(dict(trace_id=key,native=n,thinking=q,
            choices=dict(native=n['choice'],thinking=thought,native_unclear_guard='unclear' if n['choice']=='unclear' else thought)))
    if len(pending)!=30:raise ValueError('same original temporal bank required')
    root.mkdir(parents=True,exist_ok=False)
    paths=[NATIVE/'inputs/plan.json',NATIVE/'run/predictions.jsonl',NATIVE/'run/status.json',NATIVE/'fixtures/labels.json',
        QWEN/'inputs/plan.json',QWEN/'run/predictions.jsonl',QWEN/'run/status.json']
    write_json(root/'freeze.json',dict(source=sources(),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in paths},primary=PRIMARY,gate=GATE,
        rule='The same uncertainty protection already used in I62: if native argmax is unclear keep unclear, otherwise use the saved fixed1024 Qwen4B thinking choice. No thresholds fitted, no prefix selected.',
        scope='Observed old 30 temporal mechanisms; exploratory reuse of measured calls. Old I37 and I50 failures remain unchanged. Passing permits a separately frozen fresh mechanism confirmation only, not real-log or heldout activation.'))
    write_jsonl(root/'decisions.jsonl',pending)
    write_json(root/'seal.json',dict(decisions_sha256=sha256_file(root/'decisions.jsonl'),freeze_sha256=sha256_file(root/'freeze.json'),authored_labels_read=False,
        new_model_calls=0,reused_native_calls=30,reused_thinking_calls=30,
        reused_native_total_ms=sum(r['latency_ms'] for r in native.values()),
        reused_thinking_total_ms=sum(qwen[c['trace_id']]['latency_ms'] for c in by.values())))
    print(json.dumps(dict(decisions=30,freeze_sha256=sha256_file(root/'freeze.json'),new_calls=0)))


def score(root,output):
    f=read_json(root/'freeze.json');s=read_json(root/'seal.json')
    if f['source']!=sources() or f['gate']!=GATE:raise ValueError('frozen source/gate differs')
    for name,value in f['parents'].items():
        if sha256_file(ROOT/name)!=value:raise ValueError('frozen parent changed: '+name)
    if sha256_file(root/'decisions.jsonl')!=s['decisions_sha256'] or sha256_file(root/'freeze.json')!=s['freeze_sha256']:raise ValueError('decision seal differs')
    rows=list(read_jsonl(root/'decisions.jsonl'));labels=read_json(NATIVE/'fixtures/labels.json')
    scored=[{**r,'label':labels[r['trace_id']]['label']} for r in rows];metrics={}
    for method in rows[0]['choices']:
        per={c:sum(r['label']==c and r['choices'][method]==c for r in scored) for c in ('target','auxiliary','unclear')}
        false=sum(r['label']!='target' and r['choices'][method]=='target' for r in scored)
        regress={base:sum(r['choices'][base]==r['label'] and r['choices'][method]!=r['label'] for r in scored) for base in ('native','thinking')}
        metrics[method]=dict(n=30,correct=sum(per.values()),per_class=per,false_target=false,correct_regressions=regress,
            passed=sum(per.values())>=GATE['correct'] and per['target']>=GATE['target'] and false<=GATE['false_target']
                and regress['native']<=GATE['native_correct_regressions'] and regress['thinking']<=GATE['thinking_correct_regressions'])
    report=dict(primary=PRIMARY,metrics=metrics,new_model_calls=0,fresh_confirmation_allowed=metrics[PRIMARY]['passed'],
        heldout_allowed=False,cost={k:v for k,v in s.items() if k.startswith('reused_')},scope=f['scope'])
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'scored.jsonl',scored);write_json(output/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
