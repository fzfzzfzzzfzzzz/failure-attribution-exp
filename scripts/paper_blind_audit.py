"""Build independent human packets from frozen training requests and score sealed returns."""
import argparse
import hashlib
import itertools
import re
from collections import Counter, defaultdict
from pathlib import Path

from p3f_common import PUBLIC, ROOT
from fa_exp.io import digest, read_json, read_jsonl, sha256_file, write_json
from p2_common import body_hash
from p5_transport_calibrate import verify_features

OUT = ROOT / 'results/paper_readiness_v1'
FEATURES = ROOT / 'results/p5_transport_v1/features'
TEMPLATE = ROOT / 'scripts/paper_blind_packet.html'
OPS = ['inherit', 'overwrite', 'correct', 'insufficient']
FIELDS = ['file', 'search query', 'URL', 'time', 'identifier', 'ordering', 'format',
          'quantity', 'code or logic', 'other', 'insufficient']
GOLD_FREE = {'alias', 'state', 'eligible', 'steps'}
SLOTS = ('A', 'B')


def sample(rows):
    used = set()
    selected = []
    for review in (True, False):
        strata = defaultdict(list)
        for row in rows:
            if (row['route'] == 'review') != review:
                continue
            n = len(row['headers'])
            size = 'short' if n <= 5 else 'medium' if n <= 12 else 'long'
            strata[row['framework'], size].append(row)
        for bucket in strata.values():
            bucket.sort(key=lambda r: digest(['audit-paper-v1', r['trace_id']]), reverse=True)
        count = 0
        for key in itertools.cycle(sorted(strata)):
            bucket = strata[key]
            while bucket:
                row = bucket.pop()
                if row['group_id'] not in used:
                    used.add(row['group_id'])
                    selected.append((row, key[1]))
                    count += 1
                    break
            if count == 18:
                break
            if not any(strata.values()):
                raise ValueError('insufficient independent training groups')
    return selected


def packet_rows(review_rows, views):
    key = {}
    cases = []
    for row, size in review_rows:
        tid = row['trace_id']
        is_review = row['route'] == 'review'
        req = views[tid] if is_review else read_json(PUBLIC / 'train' / f'{tid}.json')
        source = row['path_request_sha256' if is_review else 'base_request_sha256']
        if body_hash(req) != source or set(req) != {'model', 'state', 'questions'}:
            raise ValueError(f'frozen request changed for {tid}')
        alias = digest(['human-packet-20261118', tid])[:12]
        steps = list(split_steps(req['state']))
        eligible = sorted(req['questions']['decisive_step']['criteria'])
        if not set(eligible) <= {h['step_id'] for h in row['headers']}:
            raise ValueError('unexpected candidate')
        cases.append(dict(alias=alias, state=req['state'], eligible=eligible, steps=steps))
        key[alias] = dict(trace_id=tid, group_id=row['group_id'], framework=row['framework'],
                          length=size, view='review' if is_review else 'base',
                          request_sha256=source, state_sha256=digest(req['state']))
    return key, cases


def split_steps(text):
    visible = text.split('\nInferred producer-to-consumer dependencies.', 1)[0]
    headers = list(re.finditer(r'^(s\d+) \| Agent [^\n]*$', visible, re.MULTILINE))
    blocks = {}
    for i, header in enumerate(headers):
        step = header[1]
        if step in blocks:
            raise ValueError('ambiguous step boundary')
        end = headers[i+1].start() if i+1 < len(headers) else len(visible)
        blocks[step] = visible[header.end():end]
    if not blocks:
        raise ValueError('no visible steps')
    return blocks


def build():
    import json
    verify_features()
    views = {r['trace_id']: r['path_request'] for r in read_jsonl(FEATURES/'train_public_views.jsonl')}
    selected = sample(list(read_jsonl(FEATURES/'train_features.jsonl')))
    # Each stratum traverses the same frozen population.
    key, cases = packet_rows(selected, views)
    dest = OUT/'blind'
    dest.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for slot in SLOTS:
        ordered = sorted(cases, key=lambda r: digest(['order', slot, r['alias']]))
        payload = dict(slot=slot, cases=ordered, fields=FIELDS, operations=OPS)
        payload['packet_id'] = digest(payload)
        text = json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c').replace('&', '\\u0026')
        directory = dest/slot
        directory.mkdir()
        path = directory/f'盲评_{slot}.html'
        path.write_text(TEMPLATE.read_text(encoding='utf8').replace('__PACKET_DATA__', text), encoding='utf8')
        manifest[slot] = dict(packet_id=payload['packet_id'], html_sha256=sha256_file(path))
    write_json(dest/'coordinator/key.json', key)
    write_json(dest/'coordinator/manifest.json', dict(packets=manifest,
               key_sha256=sha256_file(dest/'coordinator/key.json'), script_sha256=sha256_file(__file__),
               views_sha256=sha256_file(FEATURES/'train_public_views.jsonl'), n=len(cases),
               template_sha256=sha256_file(TEMPLATE), sampling='18 per frozen view, unique groups, balanced across observed framework x step count strata'))


def checked(slot, result):
    import json
    dest = OUT/'blind'
    meta = read_json(dest/'coordinator/manifest.json')
    path = dest/slot/f'盲评_{slot}.html'
    if sha256_file(path) != meta['packets'][slot]['html_sha256']:
        raise ValueError('packet hash changed')
    packet = json.loads(path.read_text(encoding='utf8').split('<script type="application/json" id="payload">')[1].split('</script>', 1)[0])
    cases = {r['alias']: r for r in packet['cases']}
    if result.get('packet_id') != packet['packet_id'] or result.get('slot') != slot or not result.get('rater', '').strip():
        raise ValueError('rater or packet mismatch')
    rows = result.get('answers', {})
    if set(rows) != set(cases):
        raise ValueError('incomplete or unexpected case set')
    for alias, row in rows.items():
        blocks = split_steps(cases[alias]['state'])
        if row.get('operation') not in OPS or row.get('field') not in FIELDS or row.get('consequence') not in ('visible', 'insufficient'):
            raise ValueError(f'{alias} missing categorical answer')
        if row.get('root') not in [*blocks, 'insufficient'] or not row.get('reason', '').strip():
            raise ValueError(f'{alias} missing root or reason')
        def quote(prefix):
            step, snippet = row.get(prefix+'Step'), row.get(prefix+'Quote', '').strip()
            if not snippet or snippet not in blocks.get(step, ''):
                raise ValueError(f'{alias} invalid {prefix} quote or step')
            return step
        if row['operation'] != 'insufficient':
            if row['field'] == 'insufficient' or int(quote('source')[1:]) >= int(quote('target')[1:]):
                raise ValueError(f'{alias} invalid source/target evidence')
        if row['consequence'] == 'visible':
            effect = quote('effect')
            if row['operation'] != 'insufficient' and int(effect[1:]) < int(row['targetStep'][1:]):
                raise ValueError(f'{alias} consequence precedes handoff')
        if row['root'] != 'insufficient' and quote('root') != row['root']:
            raise ValueError(f'{alias} root quote does not support indicated step')
    return rows


def seal(slot, path):
    result = read_json(path)
    checked(slot, result)
    dest = OUT/'blind/coordinator'/f'sealed_{slot}.json'
    with dest.open('x', encoding='utf8') as stream:
        import json
        json.dump(dict(return_sha256=sha256_file(path), result=result, digest=digest(result)), stream, ensure_ascii=False)


def agreement(pairs):
    n = len(pairs)
    if not n:
        return dict(n=0, agreement=None, kappa=None)
    left, right = map(Counter, zip(*pairs))
    observed = sum(a == b for a, b in pairs)/n
    chance = sum(left[k]*right[k] for k in left)/n**2
    return dict(n=n, agreement=observed, kappa=(observed-chance)/(1-chance) if chance < 1 else None)


def score():
    from prepare_p3_pilot import selected_labels
    dest = OUT/'blind/coordinator'
    if sha256_file(dest/'key.json') != read_json(dest/'manifest.json')['key_sha256']:
        raise ValueError('coordinator key changed')
    key = read_json(dest/'key.json')
    returns = [read_json(dest/f'sealed_{slot}.json') for slot in SLOTS]
    if any(digest(r['result']) != r['digest'] for r in returns):
        raise ValueError('sealed return changed')
    if len({r['result']['rater'].strip().casefold() for r in returns}) != 2:
        raise ValueError('two distinct human raters required')
    a,b = [checked(slot, r['result']) for slot,r in zip(SLOTS, returns)]
    labels = selected_labels({x['trace_id'] for x in key.values()})
    field = {r['trace_id']: r for r in read_jsonl(ROOT/'results/p5_field_witness_v2b/train_predictions.jsonl')}
    rel = {'executed_as_requested':'inherit', 'overwrite':'overwrite', 'correction':'correct', 'correct':'correct'}
    stats = {}
    cases = []
    for alias, meta in key.items():
        x,y = a[alias],b[alias]
        tid = meta['trace_id']
        pairs = ('sourceStep','targetStep','operation','field')
        same = all(x.get(k)==y.get(k) for k in pairs)
        audit = field[tid]
        pair_rows = [e for e in audit['links'] if (e['source'],e['dest'])==(x.get('sourceStep'),x.get('targetStep'))]
        same_field = {'attached file':'file', 'search query':'search query', 'URL':'URL', 'url':'URL', 'as-of year':'time'}
        matched = any(rel.get(e['relation'])==x['operation'] and same_field.get(e['field'],e['field'])==x['field'] for e in pair_rows)
        gold = labels[tid]['gold_step_ids']
        cases.append(dict(alias=alias, **meta, handoff_agreed=same and x['operation']!='insufficient',
            both_operation_insufficient=x['operation']==y['operation']=='insufficient',
            both_consequence_insufficient=x['consequence']==y['consequence']=='insufficient',
            extractor_matches_agreed_handoff=matched if same and x['operation']!='insufficient' and meta['view']=='review' else None,
            humans_agree_root=x['root']==y['root'], consensus_root_matches_annotation=x['root'] in gold if x['root']==y['root']!='insufficient' else None,
            model_root_correct=audit['selected'] in gold, model_step=audit['selected']))
    for view in ('review','base'):
        ids = [i for i,m in key.items() if m['view']==view]
        stats[view] = {axis:agreement([(a[i][axis],b[i][axis]) for i in ids]) for axis in ('field','operation','consequence','root')}
    write_json(dest/'paired_results.json', dict(sealed_digests=[r['digest'] for r in returns], agreement=stats, cases=cases))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('build','seal','score'))
    parser.add_argument('--slot', choices=SLOTS)
    parser.add_argument('--return-file', type=Path)
    args = parser.parse_args()
    if args.phase == 'build':
        build()
    elif args.phase == 'seal':
        if not args.slot or not args.return_file:
            parser.error('seal requires slot and return file')
        seal(args.slot, args.return_file)
    else:
        score()
