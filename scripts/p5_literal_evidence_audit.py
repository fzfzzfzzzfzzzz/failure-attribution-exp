"""Descriptive exact-quotation audit of sealed thoughts; not a truth judge."""
import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import statistics
from p3f_common import ROOT
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from p5_context_pilot import sealed_run

BANKS=(
    ('original_train','results/p5_root_risk_v1/audited/audited_plan.json','results/p5_root_risk_v1/run',
     'results/p5_prefix_consensus_v1/comparison/scored.jsonl','qwen_gated',('calibration','validation')),
    ('original_dev','results/p5_root_prefix_control_v1/inputs/plan.json','results/p5_root_prefix_control_v1/run',
     'results/p5_prefix_consensus_v1/comparison/scored.jsonl','qwen_gated',('dev',)),
    ('scoped_dev','results/p5_scoped_root_v1/inputs/plan.json','results/p5_scoped_root_v1/run',
     'results/p5_scoped_root_v1/comparison/scored.jsonl','scoped_think_gated',None))


def tokens(text):return re.findall(r'[A-Za-z_]\w*|\d+(?:\.\d+)?|[^\s]',text)


def quotes(thought,state):
    observed=tokens(state);results=[]
    for match in re.finditer(r'```[^`\n]*\n(.*?)```',thought,re.S):
        quoted=match.group(1);tt=tokens(quoted)
        if len(tt)<16:continue
        matcher=SequenceMatcher(a=tt,b=observed,autojunk=False);blocks=matcher.get_matching_blocks()
        longest=max(b.size for b in blocks);aligned=sum(b.size for b in blocks)
        results.append(dict(thought_span=[match.start(1),match.end(1)],quoted_text=quoted,tokens=len(tt),
            exact_after_whitespace_tokenization=longest==len(tt),longest_contiguous_fraction=longest/len(tt),
            ordered_token_alignment_fraction=aligned/len(tt),contains_explicit_ellipsis='...' in quoted or '…' in quoted,
            interpretation='Non-verbatim quotation is not by itself a false claim: paraphrase, omitted context and derived operations are possible.'))
    return results


def run(output):
    output.mkdir(parents=True,exist_ok=False);parents={};bank_rows={};pending=[]
    for bank,pp,rr,score,method,partitions in BANKS:
        path=ROOT/pp;p=read_json(path);status,raw=sealed_run(ROOT/rr)
        if status['plan_sha256']!=sha256_file(path) or list(raw)!=[c['trace_id'] for c in p['cases']]:raise ValueError('sealed full run required')
        parents[bank]=dict(plan_sha256=sha256_file(path),prediction_sha256=status['prediction_sha256'],scored_sha256=sha256_file(ROOT/score))
        bank_rows[bank]=[]
        for c in p['cases']:
            if c['mode']!='think':continue
            response=raw[c['trace_id']]['response'];thought=response.get('reasoning_text','');state=c['request']['state']
            key=c['trace_id'].removesuffix('__think');qq=quotes(thought,state)
            ids=set(re.findall(r'\bs\d{4}\b',thought));visible=set(re.findall(r'\bs\d{4}\b',state))|set(c['request']['questions']['decisive_step']['criteria'])
            row=dict(bank=bank,trace_id=key,valid=response['valid_output'],quoted_blocks=qq,
                quoted_blocks_count=len(qq),nonverbatim_blocks=sum(not q['exact_after_whitespace_tokenization'] for q in qq),
                unfinished_code_fence=thought.count('```')%2==1,referenced_ids_outside_public_input=sorted(ids-visible),
                request_sha256=c['request_sha256'],generated_tokens=response['usage']['generated_tokens'])
            pending.append(row);bank_rows[bank].append(row)
    write_json(output/'freeze.json',dict(source_sha256=sha256_file(__file__),parents=parents,
        definition='All closed triple-backtick blocks with >=16 lexical tokens. Whitespace differences ignored, no semantic normalization. Incomplete fences recorded separately. No thresholds fitted or predictions altered.',
        scope='Descriptive audit of already observed thought banks; not a hallucination detector, proof of truth, causal explanation or promotion rule.'))
    write_jsonl(output/'public_audit.jsonl',pending)
    write_json(output/'seal.json',dict(public_audit_sha256=sha256_file(output/'public_audit.jsonl'),private_labels_read=False))
    metrics={};scored=[]
    for bank,pp,rr,score,method,partitions in BANKS:
        correctness={r['trace_id']:r for r in read_jsonl(ROOT/score) if r['method']==method and (partitions is None or r.get('partition') in partitions)}
        rows=bank_rows[bank];grouped={}
        for group,predicate in [('all',lambda r:True),('selected_correct',lambda r:correctness[r['trace_id']]['step_correct']),
            ('selected_wrong',lambda r:not correctness[r['trace_id']]['step_correct']),('harmed',lambda r:correctness[r['trace_id']]['harmed'])]:
            rs=[r for r in rows if predicate(r)];qq=[q for r in rs for q in r['quoted_blocks']]
            grouped[group]=dict(traces=len(rs),traces_with_code_quotes=sum(bool(r['quoted_blocks']) for r in rs),
                traces_with_nonverbatim_code=sum(r['nonverbatim_blocks']>0 for r in rs),closed_code_blocks=len(qq),
                exact_blocks=sum(q['exact_after_whitespace_tokenization'] for q in qq),unfinished_fences=sum(r['unfinished_code_fence'] for r in rs),
                outside_id_traces=sum(bool(r['referenced_ids_outside_public_input']) for r in rs),
                median_longest_contiguous_fraction=statistics.median(q['longest_contiguous_fraction'] for q in qq) if qq else None)
        metrics[bank]=grouped
        scored.extend({**r,'selected_step_correct':correctness[r['trace_id']]['step_correct'],'harmed':correctness[r['trace_id']]['harmed']} for r in rows)
    result=dict(metrics=metrics,new_model_calls=0,changed_predictions=0,heldout_allowed=False,
        interpretation='A quote can be verbatim yet causally irrelevant, or non-verbatim yet a valid derivation. These counts cannot establish hallucination rates or justify rejecting a prediction. No external answers or private rationales were consulted.')
    write_jsonl(output/'scored_audit.jsonl',scored);write_json(output/'metrics.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
