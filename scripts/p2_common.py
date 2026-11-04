"""Public-only P2 formatting, finite JSON grammar and HTTP transport."""
import hashlib
import json
import math
import re
from pathlib import Path
import sys
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from fa_exp.prompts.build import SPECIAL


def public_actor(label):
    text=str(label).strip()
    if re.fullmatch(r'Orchestrator\s+\((?:thought|->\s+[^)]+)\)',text,re.IGNORECASE):return 'Orchestrator'
    return text


def public_parts(request):
    if set(request)!={'model','state','questions'}:raise ValueError('only frozen public request fields are accepted')
    if set(request['questions'])!={'decisive_step'}:raise ValueError('unexpected question')
    q=request['questions']['decisive_step']
    if set(q)!={'type','instructions','criteria'} or q['type']!='choice':raise ValueError('not a choice contract')
    if not isinstance(request['state'],str) or not isinstance(q['instructions'],str):raise ValueError('text fields required')
    if not q['criteria'] or len(q['criteria'])>255:raise ValueError('unsupported candidate count')
    if not all(isinstance(k,str) and isinstance(v,str) for k,v in q['criteria'].items()):raise ValueError('text candidates required')
    return q


def qwen_prompt(request,tokenizer,budget=8192):
    q=public_parts(request)
    text=request['state']+'\n'+q['instructions']+'\n'
    text+='\n'.join(f'{k}: {v}' for k,v in q['criteria'].items())
    # The finite decoder supplies JSON syntax. Avoid redundant wrapper prose,
    # preserving every byte of public state, question and candidate description.
    # Same neutralization as Kev user_tokens; task text cannot forge chat delimiters.
    text=SPECIAL.sub(r'<¦\1¦>',text)
    prompt=tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=False,
        add_generation_prompt=True,enable_thinking=False)
    ids=tokenizer.encode(prompt,add_special_tokens=False)
    if len(ids)>budget:raise ValueError(f'identical public input plus Qwen chat wrapper exceeds budget: {len(ids)} > {budget}')
    return prompt,ids


class JsonChoiceGrammar:
    """All candidate JSON strings, tokenized as continuations; never sees labels."""
    def __init__(self,tokenizer,candidates,max_new_tokens=32):
        if not candidates or len(set(candidates))!=len(candidates):raise ValueError('empty/duplicate candidates')
        self.trie={};self.paths={}
        eos=tokenizer.eos_token_id
        if eos is None:raise ValueError('missing EOS')
        for candidate in candidates:
            text=json.dumps({'step_id':candidate},separators=(',',':'))
            ids=tokenizer.encode(text,add_special_tokens=False)+[eos]
            if len(ids)>max_new_tokens:raise ValueError('generation bound cannot complete grammar')
            node=self.trie
            for token in ids:node=node.setdefault(token,{})
            self.paths[candidate]=ids
    def allowed(self,prefix):
        node=self.trie
        for token in prefix:
            if token not in node:raise ValueError('generation left the finite candidate grammar')
            node=node[token]
        return list(node)


def decode_step(text,candidates):
    value=json.loads(text)
    if not isinstance(value,dict) or set(value)!={'step_id'} or value['step_id'] not in candidates:
        raise ValueError('invalid or out-of-candidate JSON')
    return value['step_id']


def body_hash(request):
    return hashlib.sha256(json.dumps(request,ensure_ascii=False).encode()).hexdigest()


class HttpPredictor:
    def __init__(self,url,endpoint,timeout=180):
        self.url=url.rstrip('/');self.endpoint=endpoint;self.timeout=timeout
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def metadata(self):
        with self.opener.open(self.url+'/v1/models',timeout=10) as r:return json.load(r)
    def predict(self,request):
        public_parts(request)
        req=urllib.request.Request(self.url+self.endpoint,data=json.dumps(request,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        with self.opener.open(req,timeout=self.timeout) as r:answer=json.load(r)
        if answer.get('error'):raise RuntimeError(answer['error'])
        choice=answer['answers']['decisive_step']['choice']
        if choice not in request['questions']['decisive_step']['criteria']:raise ValueError('response outside candidates')
        return answer
