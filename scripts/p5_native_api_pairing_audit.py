"""Verify native API serialization of frozen I122 bundles without model execution."""
import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file,digest
from fa_exp.prompts.build import Encoder
from p3f_common import frozen
from p5_fixed_requests import validate


def audit(plan_path,output):
    plan=read_json(plan_path);validate(plan)
    source=ROOT/'vendor/kev/kev/api.py';spec=importlib.util.spec_from_file_location('frozen_kev_api',source)
    native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
    encoder=Encoder(ROOT/frozen()['prompt_config']['tokenizer_json']);cases={c['trace_id']:c for c in plan['cases']};rows=[]
    for bundle in plan['bundles']:
        rec,meta=native.to_record(native.SystemOneRequest.model_validate(bundle['request']))
        # Count native serialized state/instruction/option text directly, after
        # its option-text rendering. This deliberately does not invoke the model.
        tokens=1+len(encoder.ids(rec['state']))
        for q in rec['questions']:
            tokens+=2+len(encoder.ids(q['instr']))+sum(2+len(encoder.ids(o)) for o in q['options'])
        if tokens!=bundle['input_tokens']:raise ValueError('native serialization token count differs')
        for i,cid in enumerate(bundle['case_ids']):
            case=cases[cid];old,om=native.to_record(native.SystemOneRequest.model_validate(case['request']))
            if old['state']!=rec['state'] or len(old['questions'])!=1 or old['questions'][0]!=rec['questions'][i] or om[0]!=meta[i]:
                raise ValueError('native branch serialization differs')
            rows.append(dict(case_id=cid,bundle_id=bundle['bundle_id'],native_question_index=i,
                state_sha256=digest(rec['state']),native_branch_sha256=digest(rec['questions'][i]),native_metadata=meta[i]))
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'native_branches.jsonl',rows)
    result=dict(source_sha256=sha256_file(__file__),native_api_sha256=sha256_file(source),
        plan_sha256=sha256_file(plan_path),bundles=len(plan['bundles']),original_branches=len(rows),
        all_native_state_question_metadata_identical=True,all_native_input_counts_identical=True,
        packages={n:importlib.metadata.version(n) for n in ('pydantic','tokenizers')},
        gpu_used=False,new_model_calls=0,labels_read=False,
        limitation='Checks native Pydantic/API rendering and token counts only. Native batched GPU numerical parity, actual latency and memory remain untested.')
    write_json(output/'audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();audit(a.plan,a.output)
