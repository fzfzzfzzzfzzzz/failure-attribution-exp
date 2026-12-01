"""Freeze paired source rewrites on the eight previously sealed public training requests."""
from itertools import permutations
from pathlib import Path

from paper_source_deletion import BLIND, body_ranges, locate
from paper_source_replication import DEST as PRIOR
from p2_common import body_hash
from p3f_common import ROOT, frozen
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.prompts.build import Encoder

CONFIG = ROOT / 'configs/paper_source_rewrite.json'
DEST = ROOT / 'results/paper_source_rewrite_v1'


def prior_winners(records, originals):
    audits = []
    for row in records:
        orig, key, ctrl = [row['responses'][arm] for arm in ('original', 'key_deleted', 'control_deleted')]
        third = key['choice']
        if third != ctrl['choice'] or third in (row['a'], row['b']) or orig['choice'] == third:
            continue
        state = originals[row['trace_id']]['request']['state']
        bounds = body_ranges(state)
        steps = {k: state[slice(*bounds[k])].strip() for k in (row['a'], row['b'], third)}
        ranks = {}
        for arm, response in row['responses'].items():
            p = response['probabilities']
            ranks[arm] = dict(ranked=sorted(p.items(), key=lambda x: -x[1]),
                              third_minus_a=round(p[third]-p[row['a']], 6))
        audits.append(dict(trace_id=row['trace_id'], a=row['a'], b=row['b'], third=third, steps=steps,
                           key_deleted=row['key'], control_deleted=row['control'], responses=ranks))
    if len(audits) != 2:
        raise ValueError('Unexpected prior focus cases')
    return audits


def prepare():
    cfg = read_json(CONFIG)
    old = read_json(PRIOR / 'freeze.json')
    summary = read_json(PRIOR / 'summary.json')
    for filename, expected in [('public_plan.json', old['plan']), ('design.jsonl', old['design']),
                               ('case_results.jsonl', summary['case_results_sha256'])]:
        if sha256_file(PRIOR / filename) != expected:
            raise ValueError('Prior artifact changed: ' + filename)
    if old['blind_group_overlap'] or old['key_sha256'] != sha256_file(BLIND / 'key.json'):
        raise ValueError('Blind roster integrity mismatch')
    plan = read_json(PRIOR / 'public_plan.json')
    originals = {c['trace_id'].removesuffix('__original'): c for c in plan['cases']
                 if c['trace_id'].endswith('__original')}
    audit = prior_winners(read_jsonl(PRIOR / 'case_results.jsonl'), originals)
    design = {r['trace_id']: r for r in read_jsonl(PRIOR / 'design.jsonl')}
    protocol = frozen()
    ids = [c['id'] for c in cfg['cases']]
    if (len(ids) != len(set(ids)) or set(ids) != set(design) or set(ids) != set(originals)
        or len(ids) != 8 or not set(ids) <= set(protocol['splits']['train']) or plan['split'] != 'train'
        or digest(protocol) != plan['p3_protocol_hash']):
        raise ValueError('Cohort or protocol mismatch')
    encoder = Encoder(ROOT / protocol['prompt_config']['tokenizer_json'])
    orders = sorted(permutations(cfg['arms']), key=lambda x: digest([cfg['order_seed'], x]))
    calls, rows = [], []
    for i, c in enumerate(sorted(cfg['cases'], key=lambda x: digest([cfg['order_seed'], x['id']]))):
        tid = c['id']
        previous = design[tid]
        req = originals[tid]['request']
        state = req['state']
        if (body_hash(req) != previous['source_sha256'] or c['step'] not in (previous['a'], previous['b'])
            or list(req['questions']['decisive_step']['criteria']) != previous['candidates']):
            raise ValueError('Fixed source or candidates changed: ' + tid)
        left, right = locate(state, body_ranges(state)[c['step']], c['original'])
        counts = {}
        hashes = {}
        order = orders[i % len(orders)]
        for arm in order:
            v = {**req, 'state': state[:left] + c[arm] + state[right:]}
            counts[arm] = encoder.count_request(v)
            hashes[arm] = body_hash(v)
            calls.append(dict(trace_id=tid+'__'+arm, request=v, request_sha256=hashes[arm],
                              input_tokens=counts[arm]))
        if (hashes['original'] != previous['source_sha256'] or len(set(hashes.values())) != 3
            or max(counts.values()) > plan['budget']
            or abs(counts['paraphrase']-counts['source_rewrite']) > cfg['max_paired_token_delta']):
            raise ValueError('Arm integrity or token mismatch: ' + tid)
        rows.append(dict(trace_id=tid, group_id=previous['group_id'], a=previous['a'], b=previous['b'],
                         candidates=previous['candidates'], order=order, edit=c, span=[left,right],
                         input_tokens=counts, request_hashes=hashes))
    DEST.mkdir(exist_ok=False)
    write_json(DEST / 'public_plan.json', {**plan, 'cases': calls})
    write_jsonl(DEST / 'design.jsonl', rows)
    write_json(DEST / 'prior_third_step_audit.json', audit)
    write_json(DEST / 'freeze.json', dict(plan=sha256_file(DEST / 'public_plan.json'),
               design=sha256_file(DEST / 'design.jsonl'), config=sha256_file(CONFIG),
               script=sha256_file(Path(__file__)), prior_plan=old['plan'], prior_design=old['design'],
               prior_results=summary['case_results_sha256'], blind_manifest=sha256_file(BLIND / 'manifest.json'),
               blind_group_overlap=0, private_labels_read=False, human_returns_read=False))
    for r in rows:
        print(r['trace_id'], r['input_tokens'])


if __name__ == '__main__':
    prepare()
