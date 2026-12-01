"""Audit exact copied evidence within frozen path views, without scoring labels."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
from p3f_common import ROOT
from fa_exp.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, digest
from p5_pair_consistency import development_records
from p5_local_goal import extract
from p5_typed_paths_v2 import edges, reachable


def text_view(body):
    # Do not remove comments or alter code semantics. Exclude shared webpage
    # metadata from every exact-copy observation, rather than treating it as content.
    return body.partition('The following metadata was extracted from the webpage:')[0].strip()


def artifacts(body):
    found = []
    for m in re.finditer(r'(?ms)^```([^\n]*)\n(.*?)^```[ \t]*$', body):
        if len(m[2].strip()) >= 64 and '[excerpt]' not in m[2]:
            found.append(dict(language=m[1].strip(), code=m[2], span=[m.start(), m.end()], sha256=digest(m[2])))
    return found


def inspect(record):
    request = record['path_request']
    state = request['state'] if request else None
    if record['route'] != 'review':
        return dict(trace_id=record['trace_id'], route=record['route'], pairs=[], state_sha256=digest(state))
    node_ids = re.findall(r'(?m)^(s\d+) \| Agent [^\n]+\n', state.partition('\n\nInferred producer-to-consumer dependencies.')[0])
    graph = edges(state)
    bodies = {n: extract(state, n)[1] for n in node_ids}
    pairs = []
    for a, b in combinations(node_ids, 2):
        if not a < b:
            raise ValueError('execution order differs')
        left, right = text_view(bodies[a]), text_view(bodies[b])
        exact_visible = len(left) >= 64 and left == right
        untruncated_body = exact_visible and '[excerpt]' not in bodies[a] and '[excerpt]' not in bodies[b]
        first, second = artifacts(left), artifacts(right)
        same = sorted({x['sha256'] for x in first} & {x['sha256'] for x in second})
        if not (exact_visible or same):
            continue
        pairs.append(dict(source=a, target=b, typed_reachable=reachable(graph, a, b, True),
            source_in_pool=a in record['pool'], target_in_pool=b in record['pool'],
            complete_public_body_identical=untruncated_body, identical_visible_body=exact_visible,
            body_was_truncated='[excerpt]' in bodies[a] or '[excerpt]' in bodies[b],
            shared_complete_code_sha256=same,
            body_sha256={a:digest(bodies[a]),b:digest(bodies[b])},
            comment='A full code artifact match does not prove entire steps equivalent or establish the error identity. A clipped-body match is not a full-body match.'))
    return dict(trace_id=record['trace_id'], route=record['route'], pairs=pairs, state_sha256=digest(state))


def run(output):
    directory = ROOT/'results/p5_transport_v1/features'
    manifest = read_json(directory/'manifest.json')
    if sha256_file(directory/'train_features.jsonl') != manifest['training_feature_sha256']:
        raise ValueError('training features changed')
    features = {r['trace_id']: r for r in read_jsonl(directory/'train_features.jsonl')}
    train = [{**features[r['trace_id']], 'path_request':r['path_request']} for r in read_jsonl(directory/'train_public_views.jsonl')]
    _, dev = development_records()
    details, counts = [], {}
    for cohort, records in [('train',train),('dev',dev)]:
        rr = [{**inspect(r),'cohort':cohort} for r in records]
        details.extend(rr)
        pairs = [p for r in rr for p in r['pairs']]
        counts[cohort] = dict(n=len(rr), reviewed=sum(r['route']=='review' for r in rr),
            traces_with_any_copy=sum(bool(r['pairs']) for r in rr), copy_pairs=len(pairs),
            complete_body_matches=sum(p['complete_public_body_identical'] for p in pairs),
            complete_body_on_path_and_both_candidates=sum(p['complete_public_body_identical'] and p['typed_reachable'] and p['source_in_pool'] and p['target_in_pool'] for p in pairs),
            code_matches=sum(bool(p['shared_complete_code_sha256']) for p in pairs),
            clipped_body_matches=sum(p['identical_visible_body'] and p['body_was_truncated'] for p in pairs))
    output.mkdir(parents=True,exist_ok=False)
    write_jsonl(output/'public_copy_audit.jsonl',details)
    write_json(output/'metrics.json',dict(counts=counts, private_labels_read=False, actual_model_calls=0,
        audit_sha256=sha256_file(output/'public_copy_audit.jsonl'),
        public_training_views_sha256=sha256_file(directory/'train_public_views.jsonl'),
        source={n:sha256_file(ROOT/'scripts'/n) for n in (Path(__file__).name,'p5_local_goal.py','p5_typed_paths_v2.py')},
        scope='Coverage audit only. Copies do not imply factual correctness or counterfactual root identity. No candidate, gate, evidence or decision changes. No attribution metrics or heldout runs.'))
    print(json.dumps(counts,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
