"""Align prior case judgments with strictly earlier public observations and with the old Kev view."""
from paper_branch_transfer import DEST as OLD, ROOT, body_ranges, read_json, read_jsonl, sha256_file, write_jsonl

DEST = ROOT/'results/paper_evidence_visibility_v1'
SPEC = ROOT/'configs/paper_visibility_audit.json'


def audit():
    spec=read_json(SPEC)
    tids={r['trace_id'] for r in spec}
    traces={r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in tids}
    assert sha256_file(OLD/'public_plan.json')==read_json(OLD/'freeze.json')['plan']
    views={c['trace_id'].removesuffix('__original'):c['request']['state'] for c in read_json(OLD/'public_plan.json')['cases']
           if c['trace_id'].endswith('__original')}
    out=[]
    for item in spec:
        trace=traces[item['trace_id']]
        view=views[item['trace_id']]
        bounds=body_ranges(view)
        anchors=[]
        for n,literal in item['anchors']:
            assert 0<=n<item['step']
            k=f's{n:04}'
            raw=trace['steps'][n-1]['content'] if n else trace['task_query']
            pos=raw.index(literal)
            excerpt=view[slice(*bounds[k])] if k in bounds else ('' if n else view.split('Observed excerpts')[0])
            anchors.append(dict(step=k if n else 'task',start=pos,end=pos+len(literal),text=literal,
                                literal_in_same_kev_excerpt=literal in excerpt,
                                literal_anywhere_in_old_request=literal in view))
        out.append(dict(**{k:v for k,v in item.items() if k!='anchors'},anchors=anchors,
                        observed_step_text=trace['steps'][item['step']-1]['content']))
    DEST.mkdir(exist_ok=True)
    write_jsonl(DEST/'prior_claim_audit.jsonl',out)
    print(len(out),'temporally checked judgments')


if __name__=='__main__':
    audit()
