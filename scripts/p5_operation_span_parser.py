"""Verbatim operation-span candidates; lexical classes are hypotheses, not truth."""
import re

KEEP=re.compile(r'\b(?:retain(?:s|ed|ing)?|keep|keeps|kept|keeping|reuse[ds]?|reusing|copy|copies|copied|copying|inherit(?:s|ed|ing)?|preserv(?:e[ds]?|ing))\b',re.I)
WRITE=re.compile(r'\b(?:set|sets|setting|restor(?:e[ds]?|ing)|chang(?:e[ds]?|ing)|replac(?:e[ds]?|ing)|assign(?:s|ed|ing)?|remov(?:e[ds]?|ing)|add(?:s|ed|ing)?|revers(?:e[ds]?|ing)|reduc(?:e[ds]?|ing)|increas(?:e[ds]?|ing)|switch(?:es|ed|ing)?|construct(?:s|ed|ing)?|build|builds|built|building|rebuild|rebuilds|rebuilt|rebuilding|wrote|write|writes|writing|lowercas(?:e[ds]?|ing)|uppercas(?:e[ds]?|ing)|select(?:s|ed|ing)?|exclud(?:e[ds]?|ing)|reappl(?:y|ies|ied|ying)|appl(?:y|ies|ied|ying)|sort(?:s|ed|ing)?)\b',re.I)
NEGATIVE=re.compile(r'\b(?:no|not|never|neither|without)\b',re.I)
BOUNDARY=re.compile(r'[;,.](?=\s)|\b(?:and|but|while|whereas)\b',re.I)


def lexical_events(text):
    events=[]
    for kind,pattern in (('inherit',KEEP),('overwrite',WRITE)):
        for match in pattern.finditer(text):
            # Conservative local syntactic window, not general negation parsing.
            prefix=text[max(0,match.start()-75):match.start()]
            prefix=re.split(r'[;,.]|\b(?:and|but|while|whereas)\b',prefix,flags=re.I)[-1]
            if NEGATIVE.search(prefix):continue
            # In "kept the reversed traversal" or "retained the added one",
            # the participle describes the carried value, not a second write.
            # Only this narrow, explicit carry-complement grammar is handled.
            if kind=='overwrite':
                carries=list(KEEP.finditer(prefix))
                if carries and re.fullmatch(r'\s*(?:(?:the|a|an|that|this|preceding|inherited|already)\s+)*',prefix[carries[-1].end():],re.I):
                    continue
            events.append(dict(kind=kind,start=match.start(),end=match.end(),text=match[0]))
    return sorted(events,key=lambda r:r['start'])


def operation_spans(body):
    events=lexical_events(body)
    kinds={r['kind'] for r in events}
    if not kinds:return []
    # A single action class may govern a coordinated list of several properties.
    # Keep that list intact; split mixed action classes to let the reader locate
    # the relevant property-specific phrase instead of judging the whole step.
    if len(kinds)==1:
        return [dict(start=0,end=len(body),text=body,lexical_kind=next(iter(kinds)),events=events)]
    boundaries=[0]+[m.end() for m in BOUNDARY.finditer(body)]+[len(body)]
    candidates=[]
    for start,end in zip(boundaries,boundaries[1:]):
        text=body[start:end];left=len(text)-len(text.lstrip());right=len(text.rstrip())
        start+=left;end=start+max(0,right-left);text=body[start:end]
        local=lexical_events(text);local_kinds={r['kind'] for r in local}
        if not local:continue
        candidates.append(dict(start=start,end=end,text=text,
            lexical_kind=next(iter(local_kinds)) if len(local_kinds)==1 else 'unknown',events=local))
    if any(body[c['start']:c['end']]!=c['text'] for c in candidates):raise AssertionError('nonverbatim candidate')
    return candidates


def current_body(state,step):
    boundary='\n\nCurrent operation at '+step+':\n'
    if state.count(boundary)!=1:raise ValueError('current operation boundary differs')
    return state.partition(boundary)[2]


def aggregate(answer,spans):
    mapping={f'p{i:02d}':r['lexical_kind'] for i,r in enumerate(spans)}
    mapping['unestablished']='unknown'
    if set(answer['probabilities'])!=set(mapping):raise ValueError('span choices differ')
    probabilities={k:sum(p for c,p in answer['probabilities'].items() if mapping[c]==k) for k in ('inherit','overwrite','unknown')}
    ordered=sorted(probabilities,key=lambda k:-probabilities[k])
    choice=ordered[0] if probabilities[ordered[0]]>probabilities[ordered[1]] else 'unknown'
    return dict(choice=choice,probabilities=probabilities,selected_span_class=mapping[answer['choice']])
