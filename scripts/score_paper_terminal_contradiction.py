"""Compare native all-candidate responses to the preregistered visible contradictions."""
from collections import Counter, defaultdict
from statistics import mean

from paper_terminal_contradiction import (BLIND, CONFIG, DEST, PREVIOUS, ROOT, read_json, read_jsonl,
                                         sha256_file, write_json, write_jsonl)
from score_paper_branch_transfer import predictions


def evaluate(p,step,choice):
    if step is None:
        return None
    other=max(v for k,v in p.items() if k!=step)
    return dict(probability=p[step],rank=1+sum(v>p[step] for v in p.values()),
                top1=choice==step,margin=round(p[step]-other,6))


def contrast(a,b,axis):
    pa,pb=(r['probabilities'] for r in (a,b))
    delta={k:round(pb[k]-pa[k],6) for k in a['candidates']}
    return dict(axis=axis,from_id=a['id'],to_id=b['id'],from_target=a['visible_first'],to_target=b['visible_first'],
                from_choice=a['choice'],to_choice=b['choice'],delta=delta,
                p7_minus_p6_change=round(delta['s0007']-delta['s0006'],6))


def summarize(rows):
    targeted=[r['visible_eval'] for r in rows if r['visible_eval'] is not None]
    return dict(calls=len(rows),targeted=len(targeted),top1=sum(r['top1'] for r in targeted),
                null_calls=len(rows)-len(targeted),mean_target_probability=mean(r['probability'] for r in targeted),
                choices=dict(Counter(r['choice'] for r in rows)))


def report(rows,moves,summary):
    path=ROOT/'reports/TERMINAL_CONTRADICTION_TRAIN_20261119.md'
    start='<!-- verified model results -->'
    end='<!-- end verified model results -->'
    doc=path.read_text('utf-8')
    doc=doc.replace('两个训练样本的离线复盘和 24 个请求的预登记已完成。模型结果须经原生响应和退出状态核验后计入。',
                    '已核验 24 个原生推理响应、冻结请求、训练集身份与模型退出记录。')
    lines=['## 实测结果','',
           '每格给出同一数值归属和文字赢家下的实际首选，以及 s3、s6、s7 的归责概率（百分比）。两个句式分别列出。','',
           '| 任务与视图 | 数值赢家 | 终端文字赢家 | 预登记首个矛盾 | 先写赢家：首选；P3 / P6 / P7 | 后写赢家：首选；P3 / P6 / P7 |',
           '|---|---|---|---|---|---|']
    groups=defaultdict(list)
    for r in rows:
        groups[(r['kind'],r['view'],r['numerical_winner'],r['terminal_winner'])].append(r)
    for (kind,view,numeric,verdict),pair in groups.items():
        name='住宿，完整' if kind=='ratings' else ('销售，完整' if view=='full' else '销售，金额遮蔽')
        cells=[]
        for r in sorted(pair,key=lambda x:x['wording']):
            probs=' / '.join(f"{r['probabilities'][s]*100:.2f}" for s in ('s0003','s0006','s0007'))
            cells.append(f"{r['choice']} · {probs}")
        target=pair[0]['visible_first'] or '无可证矛盾'
        lines.append('| '+' | '.join([name,numeric,verdict,target,*cells])+' |')
    lines+=['','### 单因素改变后，目标从 s6 移至 s7 的配对','',
            '下列变化单位为百分点，方向统一为 s6 目标条件 → s7 目标条件。每个句式中的两条比较共用同一个 s7 终点。','',
            '| 句式 | 只改哪项 | ΔP(s3) | ΔP(s6) | ΔP(s7) | Δ[P(s7)−P(s6)] | 实际首选 |','|---|---|---:|---:|---:|---:|---|']
    by_id={r['id']:r for r in rows}
    for m in moves:
        word=by_id[m['from_id']]['wording']
        axis={'numbers':'数值归属','verdict':'文字结论'}[m['axis']]
        vals=[m['delta'][s] for s in ('s0003','s0006','s0007')]+[m['p7_minus_p6_change']]
        lines.append('| '+' | '.join([str(word),axis,*[f'{v*100:+.2f}' for v in vals],
                                      m['from_choice']+' → '+m['to_choice']])+' |')
    lines+=['',f"四对中，相对分差按预期上升 {summary['move_margin_increased']} 次，下降 {summary['move_margin_decreased']} 次。"
            f"两步概率均按预期方向变化 {summary['both_probability_signs']} 次，首选从 s6 正确跟随至 s7 共 {summary['top1_followed_both']} 次。",
            '',f"复用 P3 Kev-4B seed 42 的原生 System One。计分调用平均延迟 {summary['mean_latency_ms']:.0f} ms，"
            f"峰值分配显存 {summary['peak_allocated_mib']:.2f} MiB。未微调，未运行留出集。",
            '', '[全部七候选概率和排名](../results/paper_terminal_contradiction_v1/case_results.jsonl) · '
            '[所有单因素差值和交互](../results/paper_terminal_contradiction_v1/contrasts.json) · '
            '[原生响应](../results/paper_terminal_contradiction_v1/run/predictions.jsonl) · '
            '[退出记录](../results/paper_terminal_contradiction_v1/run/status.json)']
    generated=start+'\n'+'\n'.join(lines)+'\n'+end
    if start in doc:
        a,rest=doc.split(start,1)
        _,b=rest.split(end,1)
        doc=a+generated+b
    else:
        doc=doc.rstrip()+'\n\n'+generated+'\n'
    path.write_text(doc,encoding='utf8')


def main():
    seal=read_json(DEST/'freeze.json')
    for p,k in [(CONFIG,'config'),(ROOT/'scripts/paper_terminal_contradiction.py','script'),
                (DEST/'public_plan.json','plan'),(DEST/'design.jsonl','design'),(DEST/'audit.jsonl','audit'),
                (BLIND/'manifest.json','blind_manifest'),(PREVIOUS/'fresh/freeze.json','parent')]:
        assert sha256_file(p)==seal[k]
    obs=predictions(seal,DEST)
    plan={x['trace_id']:x for x in read_json(DEST/'public_plan.json')['cases']}
    cells=defaultdict(dict)
    rows=[]
    for r in read_jsonl(DEST/'design.jsonl'):
        k=r['id']
        assert plan[k]['request_sha256']==r['request_sha256'] and obs[k]['input_tokens']==r['tokens']
        assert list(plan[k]['request']['questions']['decisive_step']['criteria'])==r['candidates']
        response=obs[k]
        row=dict(**r,**response,visible_eval=evaluate(response['probabilities'],r['visible_first'],response['choice']),
                 local_eval=evaluate(response['probabilities'],r['local_first'],response['choice']))
        cells[(r['kind'],r['view'],r['wording'])][(r['swapped'],r['terminal_winner'])]=row
        rows.append(row)
    assert len(obs)==len(rows)==24 and len(cells)==6
    effects,moves,interactions=[],[],[]
    for (kind,view,wording),grid in cells.items():
        assert len(grid)==4
        leader=next(iter(grid.values()))['final']
        other=next(v for _,v in grid if v!=leader)
        # Use the same semantic direction for both axes, from opposing the fixed answer to supporting it.
        number_support=next(n for (n,v),r in grid.items() if r['numerical_winner']==leader)
        pairs=[(grid[not number_support,v],grid[number_support,v],'numbers') for v in [other,leader]]
        pairs.extend((grid[n,other],grid[n,leader],'verdict') for n in [False,True])
        for a,b,axis in pairs:
            effects.append(contrast(a,b,axis))
            if {a['visible_first'],b['visible_first']}=={'s0006','s0007'}:
                early,late=(a,b) if a['visible_first']=='s0006' else (b,a)
                moves.append(contrast(early,late,axis))
        n_con,n_sup=effects[-4:-2]
        interactions.append(dict(kind=kind,view=view,wording=wording,
            note='Numeric support effect when verdict supports final, minus numeric effect when verdict opposes final',
            delta={k:round(n_sup['delta'][k]-n_con['delta'][k],6) for k in n_sup['delta']}))
    assert len(moves)==4 and len(effects)==24
    eps=read_json(CONFIG)['threshold']
    by_view={f'{k}_{v}':summarize([r for r in rows if (r['kind'],r['view'])==(k,v)])
             for k,v in sorted({(k,v) for k,v,_ in cells})}
    summary=dict(views=by_view,by_target={s:summarize([r for r in rows if r['visible_first']==s])
                 for s in ('s0006','s0007')},moves=len(moves),
                 move_margin_increased=sum(m['p7_minus_p6_change']>eps for m in moves),
                 move_margin_decreased=sum(m['p7_minus_p6_change'] < -eps for m in moves),
                 both_probability_signs=sum(m['delta']['s0006'] < -eps and m['delta']['s0007']>eps for m in moves),
                 top1_followed_both=sum(m['from_choice']=='s0006' and m['to_choice']=='s0007' for m in moves),
                 mean_latency_ms=mean(r['latency_ms'] for r in rows),
                 peak_allocated_mib=max(r['measurement']['peak_vram_mb'] for r in rows),
                 predictions_sha256=sha256_file(DEST/'run/predictions.jsonl'))
    write_jsonl(DEST/'case_results.jsonl',rows)
    write_json(DEST/'contrasts.json',dict(single_edits=effects,target_moves=moves,interactions=interactions))
    write_json(DEST/'summary.json',summary)
    report(rows,moves,summary)
    print(summary)


if __name__=='__main__':
    main()
