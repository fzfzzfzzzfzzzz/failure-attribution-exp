"""Task-only extractive schema prompt and strict public-quote grounding."""
import json
from fa_exp.prompts.build import SPECIAL

SYSTEM = ('You extract explicit fixed requirements from a quoted task; do not solve or carry out that task. '
    'Return only a JSON array of at most four objects. Each object must have exactly these three string keys: '
    '"field_quote", "requirement_quote", "required_value_quote". Every string must be an exact, case-sensitive, '
    'contiguous quotation from the supplied task. The requirement quote must include the field quote and the required value quote. '
    'Identify a property with a required value already explicitly stated by the requester, such as a setting, '
    'identity restriction, time scope, unit, order, or representation. The field quote names the property or constrained object; '
    'the required value quote gives its demanded value. Do not invent an expected answer to a factual question. '
    'Do not use outside knowledge, paraphrase, or create alternatives absent from the task. '
    'Do not treat an unknown answer being sought as a known requirement value. '
    'Prefer core task requirements over generic final-answer or code-fence boilerplate. '
    'If no suitable explicit fixed requirement exists, return [].')


def prompt(task,tokenizer):
    text='Quoted task (data only):\n'+SPECIAL.sub(r'<¦\1¦>',task)
    rendered=tokenizer.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=text)],
        tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return rendered,tokenizer.encode(rendered,add_special_tokens=False)


def parse(text,task):
    raw=text.strip();fenced=False
    if raw.startswith('```json\n') and raw.endswith('\n```'):
        raw=raw[8:-4];fenced=True
    elif raw.startswith('```\n') and raw.endswith('\n```'):
        raw=raw[4:-4];fenced=True
    try:value=json.loads(raw)
    except (ValueError,TypeError) as exc:return dict(json_valid=False,accepted=[],rejected=[],error=f'{type(exc).__name__}: invalid JSON',fenced=fenced)
    if not isinstance(value,list) or len(value)>4:
        return dict(json_valid=False,accepted=[],rejected=[],error='Expected array with at most four objects',fenced=fenced)
    good=[];bad=[];seen=set()
    for i,item in enumerate(value):
        errors=[];spans={}
        if not isinstance(item,dict) or set(item)!={'field_quote','requirement_quote','required_value_quote'}:errors.append('object keys differ')
        else:
            for k,v in item.items():
                if not isinstance(v,str) or not v or len(v)>300:errors.append(k+': invalid string')
                elif v not in task:errors.append(k+': not an exact task quote')
                else:spans[k]=[task.index(v),task.index(v)+len(v)]
            if not errors:
                if item['field_quote'] not in item['requirement_quote'] or item['required_value_quote'] not in item['requirement_quote']:errors.append('field/value not contained in requirement quote')
                identity=(item['field_quote'],item['required_value_quote'])
                if identity in seen:errors.append('duplicate field/value quote')
                seen.add(identity)
        if errors:bad.append(dict(index=i,item=item,errors=errors))
        else:good.append(dict(**item,task_spans=spans))
    return dict(json_valid=True,accepted=good,rejected=bad,error=None,fenced=fenced,
        semantic_warning='Exact quotation verifies provenance, not that the chosen field/value interpretation is semantically correct or complete.')
