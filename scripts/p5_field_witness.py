"""Extract scoped field operations from the frozen visible text (stdlib, Python 3.9+)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

# A complete affirmative clause is necessary. One clause may set field A while
# another keeps field B in the same step. Never infer copy from equality alone.
CLAUSE = re.compile(r"(?:^|[;\n]|\.\s+)\s*I\s+(?:(?P<keep>kept the preceding)\s+(?P<kf>[\w -]{2,80}?)\s+as|(?P<set>set|reset|restored)\s+(?P<sf>[\w -]{2,80}?)\s+to)\s+(?P<value>[^;\n.]{1,100})(?=;|\.|$)", re.I)
QUERY = re.compile(r"""(?im)^\s*(?:please\s+)?(?:search(?:\s+\w+)?\s+for|look\s+up)\s+(['"“‘])(?P<val>[^\n'’"”]{2,220})['"’”]""")
TYPED = re.compile(r"""(?im)^I typed (['"“‘])(?P<val>[^\n'’"”]{2,220})['"’”] (?:into|in)\b""")
FILE = re.compile(r"(?:\./)?data/[\w.-]+\.(?:xlsx?|csv|pdf|txt|json|png|docx)\b", re.I)
PATTERNS = {
    "attached file": FILE,
    "NHLE entry number": re.compile(r"\bNHLE(?:\s+(?:list|entry|number|no\.?|id))*\s*[:#]?\s*(?P<val>\d{6,8})\b", re.I),
    "as-of date": re.compile(r"\bas of\s+(?P<val>(?:(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+)?(?:19|20)\d{2})\b", re.I),
    "season": re.compile(r"\bseason\s+(?P<val>\d{1,2})\b", re.I),
}
def literal(value):
    return " ".join(value.strip().split()).casefold()

def field_value(field,value):
    return value.removeprefix('./') if field=='attached file' else literal(value)

def named_operations(body):
    events = []
    for m in CLAUSE.finditer(body):
        f = m.group('kf') or m.group('sf')
        v = m.group('value').strip()
        if re.search(r"\b(?:if|unless|but|and I|or|not)\b|\[excerpt\]", v, re.I):
            continue
        events.append(dict(field=literal(f), value=v, role='inherit' if m.group('keep') else 'overwrite',
                           span=list(m.span()), quote=m.group()))
    return events

def goal_values(task):
    # Only an explicitly named, unique task restriction is a comparison target.
    out = {}
    for field, pattern in PATTERNS.items():
        vals = {m.groupdict().get('val', m.group()) for m in pattern.finditer(task)}
        if len(vals) == 1:
            out[field] = vals.pop()
    return out

def natural_operations(body):
    events = named_operations(body)
    def emit(field, value, role, start, end):
        events.append(dict(field=field, value=value, role=role, span=[start,end], quote=body[start:end]))
    # Limit scope to the tool argument and the instruction that supplies it.
    # Page contents, search snippets and metadata cannot establish an assignment.
    for pattern, role in ((QUERY,'delegate'),(TYPED,'execute')):
        for m in pattern.finditer(body.split('The web browser is open to the page')[0]):
            text=m.group('val')
            emit('search query', text, role, *m.span())
            for field, p in PATTERNS.items():
                for prop in p.finditer(text):
                    emit(field, prop.groupdict().get('val',prop.group()), role, *m.span())
    instruction=re.match(r'(?i)^(?:please\s+)?(?:search\s+for|look\s+up)\b[^\n]{1,400}',body)
    if instruction and not QUERY.match(instruction.group()):
        for field,p in PATTERNS.items():
            for prop in p.finditer(instruction.group()):
                emit(field,prop.groupdict().get('val',prop.group()),'delegate',0,instruction.end())
    for m in re.finditer(r'(?i)\A(?:(?:please\s+)?(?:open|read|inspect)\b[^\n]{0,140}|Path:\s*)',body):
        line=body[m.start():].split('\n',1)[0]
        files=list(FILE.finditer(line))
        if len(files)==1:
            emit('attached file',files[0].group(),'execute' if line.startswith('Path:') else 'delegate',m.start(),m.start()+files[0].end())
    return events

def unique_events(events):
    # Multiple statements for a field in a step are ambiguous unless identical.
    by_field={}
    for e in events:
        by_field.setdefault(e['field'],[]).append(e)
    return {f:es[0] for f,es in by_field.items()
            if len({(e['role'],field_value(f,e['value'])) for e in es})==1}

def relation(before, after, target):
    field=before['field']
    old, new = field_value(field,before['value']), field_value(field,after['value'])
    same = old == new
    if after['role']=='inherit' and same:
        return 'inherit'
    if before['role']=='delegate' and after['role']=='execute' and same:
        return 'executed_as_requested'
    if after['role']=='overwrite' or (before['role']=='delegate' and after['role']=='execute' and not same):
        if target is not None and old!=field_value(field,target) and new==field_value(field,target):
            return 'correction'
        return 'overwrite'
    return 'unknown'

def diagnose(record):
    strict=record['strict']
    result=dict(selected=strict, events={}, links=[], reason='outside_review')
    if record['route']!='review':
        return result
    targets=goal_values(record['task'])
    events={step:unique_events(natural_operations(body)) for step,body in record['bodies'].items()}
    result.update(events=events,targets=targets,reason='insufficient_evidence')
    violations=[]
    for a,b in record['edges']:
        for field in sorted(events.get(a,{}).keys() & events.get(b,{}).keys()):
            x,y=events[a][field],events[b][field]
            target=targets.get(field)
            op=relation(x,y,target)
            result['links'].append(dict(source=a,dest=b,field=field,relation=op,prior=x,current=y,target=target))
            if target and field_value(field,y['value'])!=field_value(field,target) and y['role']=='execute':
                parents=[s for s,d in record['edges'] if d==b and field in events.get(s,{})]
                if len(set(parents))!=1:
                    continue
                # A year-only query can legitimately narrow a month/year task.
                # Require comparable literal granularity for this temporal field.
                if field=='as-of date' and len(y['value'].split())!=len(target.split()):
                    continue
                if op=='executed_as_requested':
                    violations.append((a,b,field))
                elif op=='overwrite':
                    violations.append((b,b,field))
    # Do not select an earlier local file error if the correct artifact was
    # subsequently opened, or if its direct source is ambiguous.
    supported=set()
    for origin,end,field in violations:
        later_correct=any(s>end and field in es and field_value(field,es[field]['value'])==field_value(field,targets[field])
                          for s,es in events.items())
        if not later_correct:
            supported.add(origin)
    result['candidate_evidence']=sorted(supported)
    # A literal subtask mismatch alone does not prove decisive failure. Use it
    # only to corroborate a distinct native path proposal already in the pool.
    if supported=={record['proposal']} and record['proposal'] in record['pool'] and record['proposal']!=record['base']:
        result.update(selected=record['proposal'],reason='corroborated_field_origin')
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('expected_sha')
    p.add_argument('output',type=Path)
    args=p.parse_args()
    raw=args.input.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=args.expected_sha:
        raise ValueError('input differs from freeze')
    records=json.loads(raw)
    rows=[]
    for r in records:
        start=time.perf_counter_ns()
        result=diagnose(r)
        elapsed=(time.perf_counter_ns()-start)/1e6
        rows.append(dict(trace_id=r['trace_id'],route=r['route'],cpu_wall_ms=elapsed,**result))
    with args.output.open('x',encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')

if __name__=='__main__':
    main()
