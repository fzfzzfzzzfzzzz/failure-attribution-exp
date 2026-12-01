"""Public-view audit of attributed request fragments reused across nonlocal steps."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from p3f_common import ROOT
from fa_exp.io import read_jsonl,write_json,write_jsonl,sha256_file,digest
from p5_local_goal import extract
from p5_request_coverage import is_request
from p5_pair_consistency import development_records

TOKEN=re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")
CUE=re.compile(r'\b(?:since\s+you\s+(?:asked|requested)|as\s+you\s+(?:asked|requested)|you\s+(?:asked|requested)\s+(?:for|that)|per\s+your\s+(?:request|instruction)|following\s+your\s+(?:request|instruction))\b',re.I)
CORRECTION=re.compile(r'\b(?:ignore|ignored|disregard|disregarded|reject|rejected|incorrect|mistaken|mistake|not\s+what|rather\s+than|instead\s+of)\b',re.I)
STOP=set('a an the of in at on to for by with from and or is was were be been being i you we it this that these those as than any all your my our its their'.split())


def token_spans(text):return [(m[0].lower(),m.start(),m.end()) for m in TOKEN.finditer(text)]


def grams(text,width=5):
    words=token_spans(text);out={}
    for i in range(len(words)-width+1):
        piece=tuple(x[0] for x in words[i:i+width])
        if sum(w not in STOP and not w.isdigit() for w in piece)<2:continue
        out.setdefault(piece,[]).append((words[i][1],words[i+width-1][2]))
    return out


def cue_sentences(body):
    # Sentence-local attribution, preserving exact offsets. Quotes alone and
    # generic 'as requested' are intentionally not evidence of a past request.
    out=[]
    for match in CUE.finditer(body):
        start=max(body.rfind('\n',0,match.start())+1,0)
        end=len(body)
        boundary=re.search(r'\n|[.!?](?=\s|$)',body[match.end():])
        if boundary:end=match.end()+boundary.end()
        text=body[start:end]
        out.append(dict(start=start,end=end,text=text,cue=match[0],correction_language=bool(CORRECTION.search(text))))
    return out


def find_edges(task,nodes):
    taskgrams=grams(task);requests={s:body for s,body in nodes.items() if is_request(body)}
    sourcegrams={s:grams(body) for s,body in requests.items()};edges=[];rejected=[]
    for target,body in nodes.items():
        for sentence in cue_sentences(body):
            for gram,spans in grams(sentence['text']).items():
                if gram in taskgrams:continue
                origins=[s for s,gg in sourcegrams.items() if int(s[1:])<int(target[1:])-1 and gram in gg]
                if not origins:continue
                record=dict(target=target,phrase_tokens=list(gram),target_sentence=sentence,
                    target_phrase_spans=[[sentence['start']+a,sentence['start']+b] for a,b in spans],possible_sources=origins)
                if len(origins)!=1 or sentence['correction_language']:
                    rejected.append({**record,'reason':'ambiguous_request_origin' if len(origins)!=1 else 'correction_or_rejection_language'});continue
                source=origins[0];source_span=sourcegrams[source][gram][0]
                edges.append({**record,'source':source,'source_phrase_span':list(source_span),
                    'source_phrase':requests[source][source_span[0]:source_span[1]],
                    'target_phrase':body[record['target_phrase_spans'][0][0]:record['target_phrase_spans'][0][1]],
                    'source_request_sha256':digest(requests[source]),'target_body_sha256':digest(body)})
    # Consolidate overlapping fragments into one edge; retain all exact witnesses.
    grouped={}
    for edge in edges:grouped.setdefault((edge['source'],edge['target']),[]).append(edge)
    return [dict(source=s,target=t,witnesses=ws) for (s,t),ws in sorted(grouped.items())],rejected


def audit(output):
    if output.exists():raise FileExistsError(output)
    features={split:{r['trace_id']:r for r in read_jsonl(ROOT/f'results/p5_transport_v1/features/{split}_features.jsonl')} for split in ('train','dev')}
    trainviews={r['trace_id']:r['path_request'] for r in read_jsonl(ROOT/'results/p5_transport_v1/features/train_public_views.jsonl')}
    _,dev=development_records();devviews={r['trace_id']:r['path_request'] for r in dev}
    views={'train':trainviews,'dev':devviews};rows=[];counts={}
    parents=[ROOT/f'results/p5_transport_v1/features/{split}_features.jsonl' for split in ('train','dev')]
    parents.append(ROOT/'results/p5_transport_v1/features/train_public_views.jsonl')
    for split,records in features.items():
        emitted=[]
        for key,r in records.items():
            if r['route']!='review':continue
            request=views[split][key];state=request['state']
            headers=re.findall(r'(?m)^(s\d+) \| Agent [^\n]+\n',state)
            nodes={};task=None
            for step in headers:
                tt,body,_=extract(state,step)
                if task is not None and task!=tt:raise ValueError('task extraction differs')
                task=tt;nodes[step]=body
            edges,rejected=find_edges(task,nodes)
            existing={(e['source'],e['target']) for e in r['edges'] if e['accepted']}
            for edge in edges:
                edge.update(existing_direct_edge=(edge['source'],edge['target']) in existing,
                    source_in_fixed_pool=edge['source'] in r['pool'],target_in_fixed_pool=edge['target'] in r['pool'],
                    source_is_base=edge['source']==r['base_answer']['choice'],target_is_base=edge['target']==r['base_answer']['choice'])
            row=dict(trace_id=key,split=split,route=r['route'],pool=r['pool'],base=r['base_answer']['choice'],
                path_request_sha256=r['path_request_sha256'],state_sha256=digest(state),edges=edges,rejected=rejected)
            emitted.append(row);rows.append(row)
        counts[split]=dict(review_traces=len(emitted),traces_with_attributed_nonlocal_reuse=sum(bool(r['edges']) for r in emitted),
            edges=sum(len(r['edges']) for r in emitted),new_edges=sum(not e['existing_direct_edge'] for r in emitted for e in r['edges']),
            traces_with_candidate_source_different_from_base=sum(any(e['source_in_fixed_pool'] and not e['source_is_base'] for e in r['edges']) for r in emitted),
            rejected_phrase_reasons=dict(Counter(x['reason'] for r in emitted for x in r['rejected'])))
    output.mkdir(parents=True);write_jsonl(output/'public_edges.jsonl',rows)
    report=dict(source_sha256=sha256_file(__file__),parents={p.relative_to(ROOT).as_posix():sha256_file(p) for p in parents},
        summary=counts,new_model_calls=0,labels_read=False,changed_predictions=0,heldout_allowed=False,
        scope='Exploratory same-evidence structure audit motivated by a seen development example. Exact novelty-to-task five-word reuse plus explicit attribution to the user and a unique earlier request source suggests a claimed provenance edge, not proof that a task violation was inherited or decisive. No causal label is inferred; correction-language rejections and ambiguous origins remain visible. No new raw logs or test labels are read.')
    write_json(output/'audit.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    audit(p.parse_args().output)
