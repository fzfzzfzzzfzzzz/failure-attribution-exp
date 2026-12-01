"""Literal numerical equality checks on public text, without reference solutions."""
import argparse
import ast
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
from p3f_common import ROOT,frozen
from fa_exp.io import read_json,write_json,write_jsonl,sha256_file
from p5_graph import STATE_BOUNDARY,HEADER


MATH=re.compile(r'\\\[(.*?)\\\]|\\\((.*?)\\\)|(?<!\\)\$([^$\n]+)\$',re.S)
NUMBER=re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z')


def normalize(expression):
    text=expression.strip()
    for a,b in (('\\times','*'),('\\cdot','*'),('\\div','/'),('×','*'),('÷','/'),('−','-'),
                ('\\left',''),('\\right',''),('\\,',' '),('\\;',' '),('\\!',' ')):
        text=text.replace(a,b)
    for _ in range(8):
        newer=re.sub(r'\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}',r'((\1)/(\2))',text)
        if newer==text:break
        text=newer
    text=re.sub(r'\^\{([+-]?\d+)\}',r'**(\1)',text)
    text=text.replace('^','**')
    if len(text)>512 or not re.fullmatch(r'[\d.eE\s()+*/-]+',text):raise ValueError('non-numeric syntax or oversized expression')
    return text.strip()


def evaluate(expression):
    tree=ast.parse(expression,mode='eval')
    if sum(1 for _ in ast.walk(tree))>100:raise ValueError('expression too large')
    def visit(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            literal=ast.get_source_segment(expression,node)
            if not NUMBER.fullmatch(literal):raise ValueError('unsupported numeric literal')
            value=Fraction(literal)
        elif isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            value=visit(node.operand)*(-1 if isinstance(node.op,ast.USub) else 1)
        elif isinstance(node,ast.BinOp):
            a,b=visit(node.left),visit(node.right)
            if isinstance(node.op,ast.Add):value=a+b
            elif isinstance(node.op,ast.Sub):value=a-b
            elif isinstance(node.op,ast.Mult):value=a*b
            elif isinstance(node.op,ast.Div):value=a/b
            elif isinstance(node.op,ast.Pow) and b.denominator==1 and abs(b)<=12:value=a**int(b)
            else:raise ValueError('unsupported operator or exponent')
        else:raise ValueError('unsupported expression')
        if abs(value)>10**100 or value.denominator>10**100:raise ValueError('numeric bound exceeded')
        return value
    return visit(tree.body)


def check(left,right):
    a,b=normalize(left),normalize(right)
    av,bv=evaluate(a),evaluate(b)
    tolerance=Fraction(0)
    literal=b.replace(' ','')
    if NUMBER.fullmatch(literal) and ('.' in literal or 'e' in literal.lower()):
        exponent=Decimal(literal).as_tuple().exponent
        if abs(exponent)>100:raise ValueError('rounding exponent too large')
        tolerance=Fraction(10)**exponent/2
    return dict(left=a,right=b,left_value=str(av),right_value=str(bv),rounding_tolerance=str(tolerance),
                absolute_difference=str(abs(av-bv)),violated=abs(av-bv)>tolerance)


def witnesses(text):
    found=[];counts=Counter()
    spans=[(m.start(),m.end(),next(x for x in m.groups() if x is not None)) for m in MATH.finditer(text)]
    # Plain equations are accepted only when the entire line is numeric syntax.
    # Units and prose are never silently stripped to manufacture a check.
    for m in re.finditer(r'(?m)^([^\n]*=[^\n]*)$',text):
        if not any(a<=m.start()<b for a,b,_ in spans):spans.append((m.start(),m.end(),m[1].strip(' *`')))
    for start,end,inner in sorted(spans):
        if '=' not in inner:continue
        parts=inner.split('=')
        for left,right in zip(parts,parts[1:]):
            counts['equation_pairs_seen']+=1
            try:result=check(left,right)
            except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
                counts['unsupported_pairs']+=1;continue
            counts['supported_pairs']+=1
            if not result['violated']:continue
            counts['violated_pairs']+=1
            found.append(dict(start=start,end=end,quote=text[start:end],**result,
                claim_status='unclassified: may be endorsed, quoted, rejected, or a hypothetical example'))
    return found,dict(counts)


def scan(output):
    ids=frozen()['splits']['train'];rows=[];summary=Counter();source_files={}
    for key in ids:
        path=ROOT/'data/processed/p3_formal_v1/train'/f'{key}.json';request=read_json(path)
        if set(request)!={'model','state','questions'}:raise ValueError('unexpected public request schema')
        state=request['state'];prefix,sep,execution=state.partition(STATE_BOUNDARY)
        if not sep:raise ValueError('public trajectory boundary absent')
        headers=list(HEADER.finditer(execution));trace_has=False
        for i,h in enumerate(headers):
            start=h.end();end=headers[i+1].start() if i+1<len(headers) else len(execution)
            text=execution[start:end];claims,counts=witnesses(text);summary.update(counts)
            if not claims:continue
            trace_has=True;step=h[0].split(' | ',1)[0]
            for claim in claims:
                rows.append(dict(trace_id=key,step_id=step,**claim,
                    step_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    context=text[max(0,claim['start']-240):min(len(text),claim['end']+240)]))
        if trace_has:source_files[key]=sha256_file(path)
    output.mkdir(parents=True,exist_ok=False);write_jsonl(output/'witnesses.jsonl',rows)
    report=dict(partition='train_public_only',trajectories_scanned=len(ids),trajectories_with_witness=len(source_files),
                witnesses=len(rows),counts=dict(summary),source_files=source_files,source_sha256=sha256_file(__file__),
                model_calls=0,attribution_accuracy=None,
                scope='Numerical contradictions in quoted text, not yet verified as endorsed errors or decisive causes.')
    write_json(output/'audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='source_files'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();scan(a.output)
