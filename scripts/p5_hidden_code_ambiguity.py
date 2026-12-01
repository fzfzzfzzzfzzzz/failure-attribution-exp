"""Isolated hypothetical completions of the SAME frozen visible code excerpt."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,read_jsonl,write_json,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p5_context_pilot import clip
from p5_local_goal import extract

TRACE='livecodebench_pro_metagpt_0028'


def prepare(root):
    views=ROOT/'results/p5_root_prefix_control_v1/inputs/plan.json'
    original=ROOT/'results/p5_execution_witness_v1/inputs/plan.json'
    rawpath=ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json'
    p=read_json(views);c=next(c for c in p['cases'] if c['parent_id']==TRACE)
    _,observed,span=extract(c['request']['state'],'s0002')
    parent=read_json(original);old=next(j for j in parent['jobs'] if j['trace_id']==TRACE and j['step_id']=='s0002')
    case=next(c for c in read_json(rawpath)['cases'] if c['trace_id']==TRACE)
    full=next(s['text'] for s in case['raw_steps'] if s['step_id']=='s0002')
    block=re.fullmatch(r'```cpp\s*\n(.*?)```',full,re.S)
    if not block or block[1]!=old['code']:raise ValueError('public original code extraction differs')
    enc=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json'])
    if clip(full,enc.ids(full),420,enc).strip()!=observed.strip():raise ValueError('original frozen clipping not reproduced')
    replacements={'initial_time':('    T2 = a[0] * 2;','    T2 = 0;'),
                  'p2_definition':('        long long P2 = P * 2;','        long long P2 = P * 2 + T2;')}
    if any(full.count(a)!=1 for a,b in replacements.values()):raise ValueError('hidden expression not unique')
    jobs=[];audit=[]
    for name,changes in [('original',()),('time_zero',('initial_time',)),('p2_shifted',('p2_definition',)),('both',('initial_time','p2_definition'))]:
        alternative=full
        for key in changes:
            a,b=replacements[key];alternative=alternative.replace(a,b,1)
        visible=clip(alternative,enc.ids(alternative),420,enc)
        if visible.strip()!=observed.strip():raise ValueError('hypothetical hidden change alters visible frozen excerpt')
        code=re.fullmatch(r'```cpp\s*\n(.*?)```',alternative,re.S)[1]
        jobs.append({**old,'id':'hidden_code_'+name,'trace_id':'hypothetical_completion_'+name,
            'code':code,'code_sha256':hashlib.sha256(code.encode()).hexdigest()})
        audit.append(dict(variant=name,changes=list(changes),code_sha256=jobs[-1]['code_sha256'],
            visible_sha256=digest(visible),original_visible_sha256=digest(observed.strip()),
            exact_clipped_equality_ignoring_outer_whitespace=visible.strip()==observed.strip(),
            remaining_input_sha256=old['input_sha256']))
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir()
    plan={**parent,'jobs':jobs,'supported':[dict(trace_id='hypothetical_completion_audit',programs=4)],
        'parents':{str(p.relative_to(ROOT)):sha256_file(p) for p in (views,original,rawpath)},
        'source_sha256':sha256_file(ROOT/'scripts/p5_execution_witness.py'),
        'preparer_sha256':sha256_file(__file__),
        'scope':'Four explicitly hypothetical standalone programs, not modified benchmark traces or model inputs. Hidden initial-time/P2 definitions vary while exact420-token visible excerpt stays equal. Same already public stdin, no expected stdout or task answers. Behavior difference does not establish a correct repair or decisive attribution.'}
    write_json(root/'inputs/plan.json',plan);write_json(root/'public_visibility_audit.json',dict(parent_trace=TRACE,step='s0002',span_audit=span,variants=audit))
    write_json(root/'freeze.json',dict(source_sha256=sha256_file(__file__),plan_sha256=sha256_file(root/'inputs/plan.json'),visibility_sha256=sha256_file(root/'public_visibility_audit.json'),
        interpretation='If outputs differ, the frozen excerpt alone does not determine these program behaviors. No claim that any completion is correct for the task, no benchmark upper bound, no change to labels or candidate predictions.'))
    print(json.dumps(dict(programs=4,visible_all_equal=True,plan_sha256=sha256_file(root/'inputs/plan.json'))))


def score(root,output):
    f=read_json(root/'freeze.json');p=read_json(root/'inputs/plan.json');status=read_json(root/'run/status.json')
    if sha256_file(__file__)!=f['source_sha256'] or sha256_file(root/'inputs/plan.json')!=f['plan_sha256']:raise ValueError('frozen source/plan changed')
    if sha256_file(root/'public_visibility_audit.json')!=f['visibility_sha256']:raise ValueError('visible parity changed')
    path=root/'run/observations.jsonl'
    if status['status']!='completed_program_execution' or status['plan_sha256']!=f['plan_sha256'] or status['prediction_sha256']!=sha256_file(path) or status.get('own_live_children'):
        raise ValueError('complete sealed program run required')
    rows=list(read_jsonl(path))
    if [r['id'] for r in rows]!=[j['id'] for j in p['jobs']]:raise ValueError('program population changed')
    outputs={}
    for r,j in zip(rows,p['jobs'],strict=True):
        if r['code_sha256']!=j['code_sha256'] or r['input_sha256']!=j['input_sha256'] or r['compilation']['returncode']!=0 or not r['runs'] or any(x['returncode']!=0 or x['timed_out'] for x in r['runs']):raise ValueError('program did not execute successfully')
        outputs[r['id']]=[x['stdout'] for x in r['runs']]
    output.mkdir(parents=True,exist_ok=False)
    report=dict(actual_programs=4,actual_model_calls=0,outputs=outputs,distinct_output_vectors=len({tuple(v) for v in outputs.values()}),
        visible_excerpts_identical=True,benchmark_files_modified=False,benchmark_predictions_changed=0,heldout_allowed=False,
        interpretation=f['interpretation'],prediction_sha256=status['prediction_sha256'])
    write_json(output/'metrics.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('prepare','score'));p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.phase=='prepare':prepare(a.root)
    else:score(a.root,a.output)
