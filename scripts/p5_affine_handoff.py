"""Restricted algebra audit of explicit plan/code handoffs, without reference answers."""
import argparse
import ast
from fractions import Fraction
import json
from pathlib import Path
import re
from p3f_common import ROOT
from fa_exp.io import read_json, write_json, sha256_file
from p5_observation_pilot import clean


def add(a,b,scale=1):
    out=dict(a)
    for k,v in b.items():out[k]=out.get(k,Fraction(0))+scale*v
    return {k:v for k,v in out.items() if v}


def scale(a,n):
    return {k:v*n for k,v in a.items() if v*n}


def affine(expression, bindings):
    """No eval or executable Python; reject any non-affine/unknown syntax."""
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) is int:return {'':Fraction(n.value)} if n.value else {}
        if isinstance(n,ast.Name):
            if n.id not in bindings:raise ValueError('unknown symbol: '+n.id)
            return bindings[n.id]
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
            return scale(visit(n.operand),-1 if isinstance(n.op,ast.USub) else 1)
        if not isinstance(n,ast.BinOp):raise ValueError('unsupported syntax')
        a,b=visit(n.left),visit(n.right)
        if isinstance(n.op,ast.Add):return add(a,b)
        if isinstance(n.op,ast.Sub):return add(a,b,-1)
        if isinstance(n.op,ast.Mult):
            if set(a)<={''}:return scale(b,a.get('',0))
            if set(b)<={''}:return scale(a,b.get('',0))
            raise ValueError('nonlinear product')
        if isinstance(n.op,ast.Div) and set(b)<={''} and b.get('',0):return scale(a,1/b[''])
        raise ValueError('unsupported or nonconstant division')
    return visit(ast.parse(expression.strip(),mode='eval').body)


def exact_value(expression,values):
    """Reject inexact intermediate division, so a witness is valid for C++ too."""
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) is int:return Fraction(n.value)
        if isinstance(n,ast.Name):return Fraction(values[n.id])
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
            return visit(n.operand)*(-1 if isinstance(n.op,ast.USub) else 1)
        if not isinstance(n,ast.BinOp):raise ValueError('unsupported numeric syntax')
        a,b=visit(n.left),visit(n.right)
        if isinstance(n.op,ast.Add):return a+b
        if isinstance(n.op,ast.Sub):return a-b
        if isinstance(n.op,ast.Mult):return a*b
        if isinstance(n.op,ast.Div):
            value=a/b
            if value.denominator!=1:raise ValueError('inexact intermediate division')
            return value
        raise ValueError('unsupported numeric operation')
    return visit(ast.parse(expression.strip(),mode='eval').body)


def encoded(a):
    return {k or 'constant':str(v) for k,v in sorted(a.items())}


def normalize_math(text):
    return text.replace('a_i','A').replace('a_1','A0').replace('x','P').strip()


def base_bindings():
    return {k:{k:Fraction(1)} for k in ('A','A0','P','T','k')}


def plan_contract(text):
    equations=[m[1] for m in re.finditer(r'\$(.*?)\$',text)]
    dt=[q for q in equations if re.match(r'dt\s*=',q)]
    env=base_bindings()
    if dt:
        if len(dt)!=1:raise ValueError('ambiguous time increment')
        dt_expr=normalize_math(dt[0].split('=',1)[1]);env['dt']=affine(dt_expr,env)
        update=[q for q in equations if re.match(r'P\s*=\s*P\s*\+\s*dt',q)]
        if len(update)!=1:raise ValueError('ambiguous position update')
        pos_expr=normalize_math(update[0].split('=',1)[1])
        init=[q for q in equations if re.fullmatch(r'T\s*=\s*0',q)]
        if not init:raise ValueError('initial time not explicit')
        initial={};source=[dt[0],update[0],init[0]]
    else:
        time=[q for q in equations if re.match(r"T'\s*=",q)]
        position=[q for q in equations if re.match(r"x'\s*=",q)]
        if len(time)!=1 or len(position)!=1 or 'Time taken: $a_1$' not in text:
            raise ValueError('unsupported plan equation schema')
        dt_expr='('+normalize_math(time[0].split('=',1)[1])+')-T'
        env['dt']=affine(dt_expr,env)
        pos_expr=normalize_math(position[0].split('=',1)[1])
        initial=env['A0'];source=[time[0],position[0],'Time taken: $a_1$']
    return dict(initial=initial,increment=env['dt'],position=affine(pos_expr,env),
                raw_equations=source,expressions=dict(increment=dt_expr,position=pos_expr))


def cpp_contract(code):
    cleaned=clean('```cpp\n'+code+'\n```')
    add_match=re.search(r'\b([Tt]2)\s*\+=\s*([A-Za-z_]\w*)\s*;',cleaned)
    if not add_match:raise ValueError('no supported loop time update')
    before=cleaned[:add_match.start()]
    definitions={}
    for m in re.finditer(r'\blong long\s+(\w+)\s*=\s*([^;]+);',before):definitions[m[1]]=m[2]
    env=base_bindings();env.update(T2=scale(env['T'],2),t2=scale(env['T'],2),P2=scale(env['P'],2),x=env['P'])
    numeric={'A':10,'A0':2,'P':2,'T':2,'k':2,'T2':4,'t2':4,'P2':4,'x':2}
    resolved={};resolving=set()
    def norm(expr):return re.sub(r'a\s*\[\s*i\s*\]','A',expr)
    def resolve(name):
        if name in env:return env[name]
        if name in resolving or name not in definitions:raise ValueError('unknown/cyclic code variable '+name)
        resolving.add(name);expression=norm(definitions[name])
        for node in ast.walk(ast.parse(expression,mode='eval')):
            if isinstance(node,ast.Name) and node.id not in env:resolve(node.id)
        env[name]=affine(expression,env);numeric[name]=exact_value(expression,numeric)
        resolved[name]=expression;resolving.remove(name);return env[name]
    delta_name=add_match[2];delta=resolve(delta_name)
    position=re.search(r'\b(P2|P|x)\s*(\+=|=)\s*([^;]+);',cleaned[add_match.end():])
    if not position:raise ValueError('no position update after loop time update')
    expr=norm(position[3])
    for node in ast.walk(ast.parse(expr,mode='eval')):
        if isinstance(node,ast.Name) and node.id not in env:resolve(node.id)
    target,operator=position[1],position[2]
    if operator=='+=':expr=target+'+('+expr+')'
    factor=Fraction(1,2) if target=='P2' else Fraction(1)
    post=scale(affine(expr,env),factor);post_value=exact_value(expr,numeric)*factor
    first_loop=re.search(r'for\s*\(\s*int\s+i\s*=\s*1\s*;',cleaned)
    if not first_loop:raise ValueError('unsupported loop boundary')
    starts=list(re.finditer(r'\b'+add_match[1]+r'\s*=\s*([^;]+);',cleaned[:first_loop.start()]))
    if not starts:raise ValueError('missing explicit initial time')
    initial_expr=re.sub(r'a\s*\[\s*0\s*\]','A0',starts[-1][1])
    initial=scale(affine(initial_expr,env),Fraction(1,2))
    return dict(initial=initial,increment=scale(delta,Fraction(1,2)),position=post,
                expressions=dict(initial=initial_expr,increment=delta_name+'/2',position=expr,resolved=resolved),
                exact_numeric_witness=dict(input={k:numeric[k] for k in ('A','A0','P','T','k')},
                    time_increment=str(numeric[delta_name]/2),new_position=str(post_value),
                    all_intermediate_cpp_divisions_integral=True))


def run(output):
    execution=read_json(ROOT/'results/p5_execution_witness_v1/inputs/plan.json')
    public=read_json(ROOT/'results/p5_path_evidence_v1/dev_inputs/plan.json')['cases']
    raw={c['trace_id']:c for c in public};results=[]
    for job in execution['jobs']:
        plan=plan_contract(raw[job['trace_id']]['raw_steps'][0]['text']);program=cpp_contract(job['code'])
        env=base_bindings()
        local_task=dict(initial=env['A0'],increment=affine('(A-P-T)/2',env),position=affine('P+(A-P-T)/2+k',env))
        metrics={}
        for component in ('initial','increment','position'):
            a=plan[component];b=program[component];required=local_task[component]
            metrics[component]=dict(plan=encoded(a),code=encoded(b),code_minus_plan=encoded(add(b,a,-1)),
                plan_residual=encoded(add(a,required,-1)),code_residual=encoded(add(b,required,-1)),
                conforms_plan=a==b)
        numeric=dict(program['exact_numeric_witness']['input']);numeric['dt']=exact_value(plan['expressions']['increment'],numeric)
        plan_values={k:str(exact_value(expr,numeric)) for k,expr in plan['expressions'].items()}
        results.append(dict(trace_id=job['trace_id'],step_id=job['step_id'],code_sha256=job['code_sha256'],
            source_equations=plan['raw_equations'],program_expressions=program['expressions'],components=metrics,
            exact_numeric_witness={**program['exact_numeric_witness'],'upstream_plan_values':plan_values}))
    output.mkdir(parents=True,exist_ok=False)
    report=dict(results=results,source_sha256=sha256_file(__file__),new_model_calls=0,
        registered_units={'T2/t2':'2*T','P2/x2':'2*P','a[i]/cur_a':'A','cur_a2':'2*A','x/P':'current position P'},
        scope='One task-family adapter; affine relaxation with exact integral numeric witnesses. Does not cover all branches, rounding defects or whole-system counterfactual causality.',
        local_task_relations='At chase branch A>P+T: new elapsed time solves A-T-dt=P+dt; position after teleport is P+dt+k. Initial trigger requires T=A0.',
        execution_plan_sha256=sha256_file(ROOT/'results/p5_execution_witness_v1/inputs/plan.json'))
    write_json(output/'audit.json',report)
    for r in results:print(json.dumps(dict(trace_id=r['trace_id'],step=r['step_id'],components=r['components'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
