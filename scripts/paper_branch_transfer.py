"""Freeze a public training cohort with two prospectively identified source branches."""
from pathlib import Path

from paper_source_deletion import BLIND, FEATURES, TARGET as FIRST, body_ranges, locate
from paper_source_replication import DEST as SECOND
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from fa_exp.prompts.build import Encoder
from p2_common import body_hash
from p3f_common import ROOT, OUT, frozen

DEST = ROOT/'results/paper_branch_transfer_v1'
CONFIG = ROOT/'configs/paper_branch_transfer.json'


def prepare():
    cfg = read_json(CONFIG)
    protocol = frozen()
    enc = Encoder(ROOT/protocol['prompt_config']['tokenizer_json'])
    manifest = read_json(BLIND/'manifest.json')
    if (sha256_file(BLIND/'key.json') != manifest['key_sha256'] or
            sha256_file(FEATURES/'train_public_views.jsonl') != manifest['views_sha256']):
        raise ValueError('Roster or public requests have changed')
    prior_groups = {}
    for label, directory, field in [('first',FIRST,'design_sha256'),('second',SECOND,'design')]:
        if sha256_file(directory/'design.jsonl') != read_json(directory/'freeze.json')[field]:
            raise ValueError('Prior cohort changed')
        prior_groups[label] = {r['group_id'] for r in read_jsonl(directory/'design.jsonl')}
    prior_groups['blind'] = {r['group_id'] for r in read_json(BLIND/'key.json').values()}
    excluded = set.union(*prior_groups.values())
    # Project only membership, route and public-input checksum from the existing index.
    idx = {r['trace_id']:(r['group_id'],r['path_request_sha256']) for r in read_jsonl(FEATURES/'train_features.jsonl')
           if r['route']=='review' and r['group_id'] not in excluded}
    views = {r['trace_id']:r['path_request'] for r in read_jsonl(FEATURES/'train_public_views.jsonl') if r['trace_id'] in idx}
    rows, calls = [], []
    for c in cfg['cases']:
        t = c['trace_id']
        g, expected = idx[t]
        req = views[t]
        state = req['state']
        pool = list(req['questions']['decisive_step']['criteria'])
        donor, receiver = set(c['donor']),set(c['receiver'])
        if (body_hash(req)!=expected or t not in protocol['splits']['train'] or not donor.isdisjoint(receiver)
                or not (donor|receiver)<=set(pool) or len(receiver)<2 or c['step'] not in donor or len(c['pairs'])!=4):
            raise ValueError('Invalid branches or input: '+t)
        bounds = body_ranges(state)
        start,end = locate(state,bounds[c['step']],c['original'])
        variants = {'original':req}
        for i,pair in enumerate(c['pairs'],1):
            for arm in ('paraphrase','source'):
                variants[arm+str(i)] = {**req,'state':state[:start]+pair[arm]+state[end:]}
        hashes = {k:body_hash(v) for k,v in variants.items()}
        counts = {k:enc.count_request(v) for k,v in variants.items()}
        if (len(set(hashes.values()))!=9 or len(set(v for k,v in counts.items() if k!='original'))!=1
                or max(counts.values())>cfg['budget']):
            raise ValueError('Duplicate, token length, or budget violation: '+t)
        rows.append(dict(**c,group_id=g,candidates=pool,residual=[k for k in pool if k not in donor|receiver],
                         span=[start,end],counts=counts,hashes=hashes,source_sha256=expected,
                         branch_excerpts={k:state[slice(*bounds[k])].strip() for k in pool}))
        for key,v in variants.items():
            calls.append(dict(trace_id=t+'__'+key,request=v,request_sha256=hashes[key],input_tokens=counts[key]))
    groups = {r['group_id'] for r in rows}
    if len(groups)!=len(cfg['cases']) or groups & excluded:
        raise ValueError('Repeated or previously used group')
    calls.sort(key=lambda c:digest([cfg['seed'],c['trace_id']]))
    plan = dict(split='train',tag=cfg['tag'],budget=cfg['budget'],p3_protocol_hash=digest(protocol),
                checkpoint=read_json(OUT/'selection.json')['checkpoints'][cfg['tag']],cases=calls,
                source={n:sha256_file(ROOT/'scripts'/n) for n in ('p5_fixed_requests_wholehost.py','paper_mount_run.py')})
    DEST.mkdir(exist_ok=False)
    write_json(DEST/'public_plan.json',plan)
    write_jsonl(DEST/'design.jsonl',rows)
    write_json(DEST/'freeze.json',dict(plan=sha256_file(DEST/'public_plan.json'),design=sha256_file(DEST/'design.jsonl'),
               config=sha256_file(CONFIG),script=sha256_file(Path(__file__)),blind_manifest=sha256_file(BLIND/'manifest.json'),
               blind_roster=manifest['key_sha256'],public_views=manifest['views_sha256'],cohort_sizes={k:len(v) for k,v in prior_groups.items()},
               overlaps={k:len(v & groups) for k,v in prior_groups.items()},eligible_requests=len(views),
               eligible_groups=len({g for g,h in idx.values()}),selected_groups=len(groups),calls=len(calls),
               private_labels_read=False,human_returns_read=False))
    print('Sealed',len(calls),'training requests',[(r['trace_id'],r['counts']['paraphrase1']) for r in rows])


if __name__=='__main__':
    prepare()
