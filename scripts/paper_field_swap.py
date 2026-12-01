"""Freeze two wordings of a two-slot permutation, using only training observations."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import re

from paper_evidence_visibility import (
    BLIND, Encoder, FEATURES, FIRST, OUT, ROOT, SECOND, THIRD, body_hash, body_ranges,
    digest, frozen, read_json, read_jsonl, sha256_file, write_json, write_jsonl,
)
from paper_visibility_audit import DEST as FOURTH
from paper_source_deletion import HEADER

DEST = ROOT / 'results/paper_field_swap_v1'
CONFIG = ROOT / 'configs/paper_field_swap.json'
LEADS = ('', 'Recorded values', 'Values from the record', 'The record lists these values',
         'The following values appear in the record', 'The following two field values appear in this record',
         'The two values below are given for the corresponding fields in this record')
SLOTS = ('@VALUE_A@', '@VALUE_B@')


def bounds(state):
    if 'Observed excerpts in execution order:' in state:
        return body_ranges(state)
    headers = list(HEADER.finditer(state, state.index('Failed execution, in chronological order:')))
    return {m[1]: (m.end(), headers[i+1].start() if i+1 < len(headers) else len(state))
            for i, m in enumerate(headers)}


def base_view(req, c):
    state = req['state']
    s, a = (f's{x:04}' for x in (c['source_step'], c['claim_step']))
    steps = bounds(state)
    start, end = steps[s]
    body = state[start:end]
    if 'The following text is visible in the viewport:' in body:
        prefix = body.partition('The following text is visible in the viewport:')[0] + 'The following text is visible in the viewport:\n\n'
    else:
        prefix = '\n[output]\n' if '[output]' in body else '\n'
    suffix = '\n\n'
    if '[tool_actions]' in body:
        suffix += '[tool_actions]' + body.partition('[tool_actions]')[2]
    elif 'Observed tool call:' in body:
        suffix += '\n'.join(v for v in body.splitlines() if v.startswith('Observed tool call:')) + '\n\n'
    if c['stratum'] == 'handoff':
        line = next(x for x in body.splitlines() if 'Wingspan:' in x)
        suffix = '\n' + line + suffix
    return state[:start] + prefix + c['entity'] + '\n', suffix + state[end:], state[slice(*steps[a])]


def variants(req, c, enc):
    left, right, answer = base_view(req, c)
    labels = c['labels']
    forms = [
        f'{labels[0]}: {SLOTS[0]}\n{labels[1]}: {SLOTS[1]}',
        f'{SLOTS[1]} | {labels[1]}\n{SLOTS[0]} | {labels[0]}',
    ]
    seen = []
    claim = f"s{c['claim_step']:04}"
    for form in forms:
        options = {}
        for lead in LEADS:
            template = left + (lead + '\n' if lead else '') + form + right
            parts = re.split('(' + '|'.join(SLOTS) + ')', template)
            if any(parts.count(slot) != 1 for slot in SLOTS):
                raise ValueError('Slot collision')
            pair = {}
            for cond, vals in [('recorded', c['values']), ('swapped', c['values'][::-1])]:
                slots = dict(zip(SLOTS, vals))
                state = ''.join(slots.get(v, v) for v in parts)
                if state[slice(*bounds(state)[claim])] != answer or c['answer'] not in answer:
                    raise ValueError('Answer was modified or is missing')
                pair[cond] = {**req, 'state': state}
            if Counter(pair['recorded']['state']) != Counter(pair['swapped']['state']):
                raise ValueError('Non-permutation edit')
            lengths = {enc.count_request(v) for v in pair.values()}
            if len(lengths) == 1:
                options.setdefault(lengths.pop(), (pair, template))
        seen.append(options)
    matched = set(seen[0]) & set(seen[1])
    if not matched:
        raise ValueError(f"No common complete request length for {c['trace_id']}: {[list(v) for v in seen]}")
    target = min(matched)
    calls, templates = {}, {}
    for i, family in enumerate(seen, 1):
        pair, template = family[target]
        calls.update({f'w{i}_{arm}':v for arm, v in pair.items()})
        templates[f'w{i}'] = dict(template_sha256=digest(template),
                                  slots={slot: template.index(slot) for slot in SLOTS},
                                  field_record=template[len(left):len(template)-len(right)])
    return calls, target, templates, digest(answer)


def question_key(text):
    return ' '.join(re.findall(r'\w+', text.casefold().split('provide a concise')[0]))


def prepare():
    cfg, protocol = read_json(CONFIG), frozen()
    features = {r['trace_id']:r for r in read_jsonl(FEATURES/'train_features.jsonl')}
    roster = read_json(BLIND/'key.json')
    bm = read_json(BLIND/'manifest.json')
    assert sha256_file(BLIND/'key.json') == bm['key_sha256']
    assert sha256_file(FEATURES/'train_public_views.jsonl') == bm['views_sha256']
    protected = {'blind':list(roster.values())}
    for name, path, key in [('first',FIRST,'design_sha256'),('second',SECOND,'design'),('third',THIRD,'design'),('fourth',FOURTH,'design')]:
        assert sha256_file(path/'design.jsonl') == read_json(path/'freeze.json')[key]
        protected[name] = list(read_jsonl(path/'design.jsonl'))
    protected_groups = {k:{r['group_id'] for r in rows} for k, rows in protected.items()}
    protected_ids = {r['trace_id'] for rows in protected.values() for r in rows}
    all_groups = set.union(*protected_groups.values())
    protected_ids.update(t for t, r in features.items() if r['group_id'] in all_groups)
    wanted = {c['trace_id'] for c in cfg['cases']}
    assert len(wanted) == len(cfg['cases']) and wanted <= set(protocol['splits']['train'])
    logs = {r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in wanted|protected_ids}
    assert protected_ids <= logs.keys()
    excluded_questions = {question_key(logs[t]['task_query']) for t in protected_ids}
    path_views = {r['trace_id']:r['path_request'] for r in read_jsonl(FEATURES/'train_public_views.jsonl') if r['trace_id'] in wanted}
    enc = Encoder(ROOT/protocol['prompt_config']['tokenizer_json'])
    checkpoint = read_json(OUT/'selection.json')['checkpoints'][cfg['tag']]
    seen_groups, seen_questions = set(), set()
    batches = {'pilot':([],[]), 'fresh':([],[])}
    for c in cfg['cases']:
        t = c['trace_id']
        is_pilot = c['stratum'] == 'pilot'
        g, q = features[t]['group_id'], question_key(logs[t]['task_query'])
        if not is_pilot and (g in all_groups|seen_groups or q in excluded_questions|seen_questions):
            raise ValueError('Fresh group or question overlaps: '+t)
        seen_groups.add(g)
        seen_questions.add(q)
        req = path_views[t] if is_pilot else read_json(ROOT/'data/processed/p3_formal_v1/train'/f'{t}.json')
        assert body_hash(req) == features[t]['path_request_sha256' if is_pilot else 'base_request_sha256']
        source = logs[t]['steps'][c['source_step']-1]['content']
        windows = [dict(start=source.index(a), end=source.index(a)+len(a), text=a) for a in c['anchors']]
        authoritative = c['values'][c['queried_field']-1]
        other = c['values'][2-c['queried_field']]
        assert authoritative != other and c['answer'] in logs[t]['steps'][c['claim_step']-1]['content']
        calls, length, templates, answer_hash = variants(req, c, enc)
        candidates = list(req['questions']['decisive_step']['criteria'])
        assert all(f's{n:04}' in candidates for n in [c['source_step'],c['claim_step']])
        hashes = {k:body_hash(r) for k,r in calls.items()}
        assert len(set(hashes.values())) == 4 and length <= cfg['budget']
        rows, queue = batches['pilot' if is_pilot else 'fresh']
        rows.append(dict(**c,group_id=g,question=logs[t]['task_query'],original_sha256=body_hash(req),
                         original_tokens=enc.count_request(req),tokens=length,raw_windows=windows,
                         answer_body_sha256=answer_hash,templates=templates,candidates=candidates,hashes=hashes))
        queue.extend(dict(trace_id=t+'__'+k,request=v,request_sha256=hashes[k],input_tokens=length) for k,v in calls.items())
    # Freeze both cohorts before dispatching the pilot.
    for name,(rows,queue) in batches.items():
        directory = DEST/name
        if (directory/'freeze.json').exists():
            raise FileExistsError(directory)
        queue.sort(key=lambda x:digest([cfg['order_seed'],x['trace_id']]))
        plan = dict(split='train',tag=cfg['tag'],budget=cfg['budget'],p3_protocol_hash=digest(protocol),
                    checkpoint=checkpoint,cases=queue,source={n:sha256_file(ROOT/'scripts'/n)
                    for n in ('p5_fixed_requests_wholehost.py','paper_mount_run.py')})
        write_json(directory/'public_plan.json',plan)
        write_jsonl(directory/'design.jsonl',rows)
        selected = {r['group_id'] for r in rows}
        write_json(directory/'freeze.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
                   plan=sha256_file(directory/'public_plan.json'), design=sha256_file(directory/'design.jsonl'),
                   script=sha256_file(Path(__file__)),config=sha256_file(CONFIG),blind_manifest=sha256_file(BLIND/'manifest.json'),
                   overlaps={k:len(v&selected) for k,v in protected_groups.items()},
                   normalized_question_overlaps=sum(question_key(r['question']) in excluded_questions for r in rows),
                   calls=len(queue),groups=len(rows),private_labels_read=False,human_returns_read=False))
        print(name,[(r['trace_id'][-4:],r['original_tokens'],r['tokens']) for r in rows])


if __name__ == '__main__':
    prepare()
