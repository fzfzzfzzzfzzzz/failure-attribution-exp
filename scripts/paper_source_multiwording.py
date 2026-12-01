"""Freeze four new paired wording interventions per previously sealed training trace."""
from pathlib import Path

from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p3f_common import ROOT, frozen
from paper_source_deletion import BLIND, body_ranges, locate
from paper_source_rewrite import DEST as PREVIOUS


DEST = ROOT / 'results/paper_source_multiwording_v1'
CONFIG = ROOT / 'configs/paper_source_multiwording.json'


def prepare():
    cfg = read_json(CONFIG)
    seal = read_json(PREVIOUS/'freeze.json')
    if (seal['plan'] != sha256_file(PREVIOUS/'public_plan.json') or
            seal['design'] != sha256_file(PREVIOUS/'design.jsonl') or seal['blind_group_overlap'] or
            seal['blind_manifest'] != sha256_file(BLIND/'manifest.json')):
        raise ValueError('Previous training design or blind manifest changed')
    old_design = {r['trace_id']: r for r in read_jsonl(PREVIOUS/'design.jsonl')}
    plan = read_json(PREVIOUS/'public_plan.json')
    old_calls = {c['trace_id']: c for c in plan['cases']}
    all_old_hashes = {c['request_sha256'] for c in old_calls.values()}
    protocol = frozen()
    ids = [case['trace_id'] for case in cfg['cases']]
    if (set(ids) != set(old_design) or len(ids) != 8 or len(set(ids)) != 8 or
            not set(ids) <= set(protocol['splits']['train']) or plan['split'] != 'train' or
            plan['p3_protocol_hash'] != digest(protocol) or len({r['group_id'] for r in old_design.values()}) != 8):
        raise ValueError('Unexpected protocol or cohort')
    enc = Encoder(ROOT / protocol['prompt_config']['tokenizer_json'])
    records, calls = [], []
    for c in cfg['cases']:
        tid = c['trace_id']
        old = old_design[tid]
        orig = old_calls[tid+'__original']
        request = orig['request']
        edit = old['edit']
        state = request['state']
        start, end = locate(state, body_ranges(state)[edit['step']], edit['original'])
        if (list(request['questions']['decisive_step']['criteria']) != old['candidates']
                or old['span'] != [start, end] or body_hash(request) != old['request_hashes']['original']
                or len(c['pairs']) != cfg['n_pairs']):
            raise ValueError('Candidate, span, or original mismatch: ' + tid)
        hashes = {'original': orig['request_sha256']}
        counts = {'original': orig['input_tokens']}
        calls.append(orig)
        lengths = set()
        for i, pair in enumerate(c['pairs'], 1):
            for arm in ('paraphrase','source'):
                key = f'{arm}{i}'
                new_request = {**request, 'state': state[:start]+pair[arm]+state[end:]}
                h = body_hash(new_request)
                n = enc.count_request(new_request)
                if h in all_old_hashes or h in hashes.values() or n > plan['budget']:
                    raise ValueError('Duplicate rewrite or budget exceeded: ' + tid)
                hashes[key], counts[key] = h, n
                lengths.add(n)
                calls.append(dict(trace_id=tid+'__'+key, request=new_request, request_sha256=h, input_tokens=n))
        if len(lengths) != 1 or len(hashes) != 9:
            raise ValueError('Rewrites differ in length or count: ' + tid)
        records.append(dict(trace_id=tid, group_id=old['group_id'], a=old['a'], b=old['b'],
                            candidates=old['candidates'], step=edit['step'], original=edit['original'],
                            span=[start,end], transition=edit['transition'], held_fixed=edit['held_fixed'],
                            pairs=c['pairs'], counts=counts, hashes=hashes))
    calls.sort(key=lambda c: digest([cfg['order_seed'], c['trace_id']]))
    DEST.mkdir(exist_ok=False)
    write_json(DEST/'public_plan.json', {**plan, 'cases': calls})
    write_jsonl(DEST/'design.jsonl', records)
    write_json(DEST/'freeze.json', dict(plan=sha256_file(DEST/'public_plan.json'), design=sha256_file(DEST/'design.jsonl'),
               config=sha256_file(CONFIG), script=sha256_file(Path(__file__)), previous_plan=seal['plan'],
               previous_originals=read_json(PREVIOUS/'summary.json')['case_results_sha256'],
               blind_manifest=seal['blind_manifest'], blind_group_overlap=0, labels_read=False, human_returns_read=False))
    for r in records:
        print(r['trace_id'], r['counts']['original'], r['counts']['paraphrase1'])
    print('Sealed', len(calls), 'public training requests')


if __name__ == '__main__':
    prepare()
