"""Render a bounded pilot report from completed offline measurements only."""
import collections
from pathlib import Path
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from fa_exp.io import read_json,read_jsonl,write_json


def main():
    out=ROOT/'results/p3_pilot';c=read_json(out/'comparison.json');assert c['status']=='completed_actual_dev_only_pilot'
    freeze=read_json(ROOT/'data/splits/p3_pilot_freeze.json');arms=freeze['config']['evaluation_arms'];metrics=c['metrics']
    names=dict(zs_merged_reference='ZS merged 参考',zs_unmerged_matched='ZS unmerged 主基线',pilot_ft_unmerged='FT unmerged 128条')
    lines=['# P3 小规模试训实际结果','',
        '本轮仅完成数据复审、8 条训练烟测、128 条单次试训，以及三组固定 Pro-dev 140 条评测。',
        '**完整 P3 尚未完成；没有运行独立 Pro-test、整框架留出或原版 Who&When 测试，P4/P5 未启动。**','',
        f"dev 含 {c['dev_task_groups']} 个任务组；标签只作训练损失目标或退出模型后的离线评分，不进入模型 token。",
        '试训前配置、数据与代码已冻结；没有按本轮分数追加调参、选择多个 checkpoint 或修改测试集。','',
        '## 开发集准确率与成本','',
        '|模型路径|Agent|Step|Joint|p50 / p95端到端|峰值 allocated / reserved GiB|',
        '|---|---:|---:|---:|---:|---:|']
    for a in arms:
        m=metrics[a];s=m['overall'];t=s['latency_ms']
        lines.append(f"|{names[a]}|{s['agent_accuracy']:.2%}|{s['step_accuracy']:.2%}|{s['joint_accuracy']:.2%}|{t['p50']/1000:.3f}s / {t['p95']/1000:.3f}s|{s['peak_vram_mb']/1024:.3f} / {m['peak_reserved_mib']/1024:.3f}|")
    lines+=['','均为 lab158 单张 RTX3090，单并发、BF16、原生 System One choice，所有 140 条均计入分母。',
        '每组各有一次独立人工合成 warmup，已排除在表外。延迟为请求端端到端时间；逐条 CUDA 同步模型时间另存原始响应。',
        '三组逐条 state、候选集合及顺序、压缩后请求 SHA256 和 input token 数均一致，T=1，不拟合校准温度。',
        '原生 BF16 微调 checkpoint 使用 unmerged LoRA；因此 **FT − ZS unmerged 是主比较**。',
        f"merged 组仅作部署路径参考，两种零样本路径有 {c['merge_path_step_disagreements']}/140 次选步不同，不能把其差异归因于学习。",'',
        '|FT − matched ZS|差值 pp|trace 配对95% CI pp|任务组配对95% CI pp|',
        '|---|---:|---:|---:|']
    for axis in ['agent','step','joint']:
        t=c['ft_minus_matched_zs_trace_bootstrap'][axis];g=c['ft_minus_matched_zs_group_bootstrap'][axis]
        lines.append(f"|{axis}|{t['delta']*100:+.2f}|[{t['low']*100:+.2f}, {t['high']*100:+.2f}]|[{g['low']*100:+.2f}, {g['high']*100:+.2f}]|")
    lines+=['','bootstrap 固定 seed42、2000 次。任务组重采样保留组内相关性，样本加权计算差值。',
        '这仍是开发集上的一个 seed、16 次优化更新的小试验，不提供独立测试泛化结论。',
        f"Joint 配对转移：{c['paired_joint_transitions']}。",'',
        '## 框架与长度分层','',
        '|框架|N|ZS unmerged Agent / Step / Joint|FT Agent / Step / Joint|','|---|---:|---:|---:|']
    for frame,b in metrics[arms[1]]['by_subset'].items():
        f=metrics[arms[2]]['by_subset'][frame]
        triple=lambda m:' / '.join(f"{m[x+'_accuracy']:.2%}" for x in ['agent','step','joint'])
        lines.append(f"|{frame}|{b['n']}|{triple(b)}|{triple(f)}|")
    for a in arms[1:]:
        macro=metrics[a]['subset_macro'];lines+=['',f"{names[a]} 框架 macro Agent/Step/Joint："+' / '.join(f'{macro[x]:.2%}' for x in ['agent','step','joint'])+'。']
        position=metrics[a]['selected_position']
        lines+=[f"选首候选 {position['first_candidate_n']}/140，末候选 {position['last_candidate_n']}/140；这只是位置描述，不能单独证明或排除位置捷径。"]
        lines+=['']
        for k,s in metrics[a]['by_length'].items():
            lines.append(f"- {'压缩长轨迹' if k=='True' else '完整8K内轨迹'}：N={s['n']}，Agent/Step/Joint="+' / '.join(f"{s[x+'_accuracy']:.2%}" for x in ['agent','step','joint'])+'。')
    lines+=['','## 开发结论与失败模式','',
        '本轮开发集结果支持继续研究专用微调：主对照 Joint 从 52/140 提高至 88/140，四个已见框架的 Joint 均提高。',
        '但 FT 仍有 52/140 个 Joint 错误；9 条原本正确的样本发生退化，不能将总体提高解释为所有错误类型都改善。',
        '压缩长轨迹 FT Joint 为 10/22，DyLAN 为 4/11；这两部分仍是后续正式 P3 需要复核的薄弱点。','',
        '- 改善例 gaia_magentic-one_0030：ZS 选 coder/s0006，FT 选标注的 orchestrator/s0001；公开任务要求 April，委派却改为 beginning of 1977。',
        '- 退化例 gaia_magentic-one_0048：coder/s0002 编造 left 的反义词是 east，ZS 选对该步，FT 却选 orchestrator/s0001。',
        '- 共同错误 gaia_magentic-one_0004：coder/s0002 给出 right，orchestrator/s0003 最终改成 left；两模型都选 s0002，漏掉下游改坏答案的标注位置。','',
        '上述是公开摘录与 benchmark 标注的人工对照，不是模型生成解释，也不提供独立反事实修复证明。完整配对案例见 P3_FAILURE_CASES.md。',
        '先不追加本轮超参搜索；正式 P3 应固定训练预算与 checkpoint 规则，再用独立测试和整框架留出验证该信号。','',
        '## 训练与数据审查','',
        '额外近重复复审隔离了 4 条训练记录所属任务组，原冻结划分未改；1181 条剩余训练记录中，',
        '按公开任务组、框架轮转固定选择 128 条，36 debate / 35 DyLAN / 35 Magentic / 22 MetaGPT。',
        '128 个不同任务组；45 条按 P1 v3 规则压缩。训练 114 条单正例、14 条双正例；候选全集保持不变。',
        '多解以 Agent 与 Step 联合有效候选的均匀 soft target 监督，scalar label 仅满足原生 schema。',
        '使用原生 kev.train：冻结 BF16 底座、rank16/all LoRA + head256；seed42、lr2e-5、1epoch、batch1、checkpointing。',
        '烟测 accum1；试训 accum8，均从相同原始 Kev 初始化。候选仅作原生排列增强；none/distractor/replay 全关闭。','',
        '沿用原生 AdamW(weight_decay=0.01)、OneCycleLR(pct_start=0.1)、全局梯度裁剪1；LoRA alpha32、dropout0.05。','',
        '|训练|实际条数|优化步|总耗时秒|CUDA allocated / reserved GiB|梯度最大范数|',
        '|---|---:|---:|---:|---:|---:|']
    for kind in ['smoke','pilot']:
        s=c['training'][kind];checkpoint=ROOT/f'runs/p3_pilot_v1_{kind}'
        if not checkpoint.exists():checkpoint=out/f'checkpoints/{kind}'
        native=read_json(checkpoint/'training_metrics.json')
        losses=list(read_jsonl(out/f'{kind}_loss.jsonl'));values=[r['loss'] for r in losses]
        lines.append(f"|{kind}|{s['records_seen']}|{native['optimizer_steps']}|{s['total_wall_seconds']:.2f}|{s['peak_allocated_mib']/1024:.3f} / {s['peak_reserved_mib']/1024:.3f}|{max(g['max'] for g in native['grad_norm']):.3f}|")
        write_json(out/f'{kind}_loss_summary.json',dict(microbatches=len(values),minimum=min(values),mean=statistics.mean(values),maximum=max(values),
            note='online losses on different examples and permutations; not a before/after convergence estimate'))
    distribution=read_json(ROOT/'reports/P3_PUBLIC_DISTRIBUTION.json')
    lines+=['','公开输入分布（与标签无关；用于解释开发集权重）：','',
        '|划分|N|需压缩|输入 tokens 中位数 / 最大值|候选数中位数 / 最大值|',
        '|---|---:|---:|---:|---:|']
    for split in ['pilot_train','dev']:
        d=distribution[split]['overall']
        lines.append(f"|{split}|{d['n']}|{d['compressed_n']}|{d['tokens']['median']:.0f} / {d['tokens']['max']}|{d['candidates']['median']:.0f} / {d['candidates']['max']}|")
    lines+=['','试训按框架平衡，而冻结 dev 包含 52 debate、11 DyLAN、69 Magentic、8 MetaGPT；',
        '因此同时报告 micro 与框架 macro。DyLAN dev 的 11 条全部压缩，不能把该框架差异直接解释为单一模型能力差异。']
    lines+=['','训练梯度与权重变化已校验；逐 microbatch 损失完整保存。不同 microbatch 对应不同样本，不能把首末损失之差当作收敛证据。',
        '本轮沿用正确但较慢的 PyTorch causal-conv / gated-delta 回退，没有为提速改模型实现。',
        'CPU 原生训练合同与服务 token 一致性检查通过，52 项检查通过；实际训练和推理受 Landlock 文件读取隔离。',
        '训练只可读本次脱敏训练文件，推理不可读私有标签。标签解释与任务参考答案均未输入模型。',
        '所有本实验模型进程已退出，资源清理记录见 results/environment/p3_gpu_after.json；没有终止他人进程。','',
        'GPU0 始终未与他人 CUDA 作业共用；运行后段其他 GPU 出现他人作业，本实验没有干预。',
        '同机顺序测量并非整机独占，主机负载变化可能影响小幅延迟差；释放后状态另存 p3_gpu_settled.log。','',
        '第一组评测结束时，初版监督器因 GPU 利用率采样滞后触发退出，显存已释放且 own_live_children 为空。',
        '原异常与结果留档，独立续跑控制器增加有界空闲等待，只执行未启动阶段；未改原冻结训练/推理代码和协议。','',
        '## 可复现记录与限制','',
        f"协议哈希 `{c['protocol_hash']}`；运行源码哈希 `{c['code_hash']}`。",
        '实际训练 Git commit 见 results/p3_pilot/training_source_commit.txt；原生上游、底座和 Kev revision 保持 P1/P2 固定版本。',
        '协议详见 P3_PILOT_PROTOCOL.md；结果、420 条原始响应、配对案例、全部错误 CSV、loss 与两个 checkpoint 均保留。',
        '原始成功轨迹 ID 不全，文本相似度和公开 UUID 检测不能证明没有语义改写重叠；该限制仍保留。',
        '本轮 Pro-dev 的 FT 分数与 P2 原版184条的 Qwen 分数属于不同数据，不能据此判断微调 Kev 已超过 Qwen。',
        '历史 P1/P2 测试结果未覆盖。本轮没有新增独立测试结果，也不把 pilot 标记为完成正式 P3。','',
        '下一步应先据开发集失败与资源数据决定正式 P3 训练预算；正式训练需完整 train、多 seed，',
        '在事先固定的 checkpoint 选择规则后，再统一评测 Pro-test、框架留出和原版184条。P4/P5 仍待另行决定。']
    (ROOT/'reports/P3_FINETUNE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    pairs=list(read_jsonl(out/'paired_dev_cases.jsonl'));ids={r['trace_id'] for r in pairs}
    traces={r['trace_id']:r for r in read_jsonl(ROOT/'data/processed/traces.jsonl') if r['trace_id'] in ids}
    base={r['trace_id']:r for r in read_jsonl(out/arms[1]/'scored_predictions.jsonl')}
    ft={r['trace_id']:r for r in read_jsonl(out/arms[2]/'scored_predictions.jsonl')}
    cases=['# P3 开发集配对错误案例','',
        '以下仅作离线评审，标签与摘录未输入模型。Kev 只输出选择概率，不生成因果解释；不能将摘录当作已证明的因果机制。',
        '每类最多选前三个不同框架的实际案例，按冻结开发集顺序；全量转移与错误另存 JSONL/CSV。']
    for transition in ['improved','regressed','both_wrong']:
        selected=[];seen=set()
        for pair in pairs:
            if pair['transition']==transition and pair['subset'] not in seen:
                selected.append(pair);seen.add(pair['subset'])
            if len(selected)==3:break
        cases+=['',f'## {transition}','']
        if not selected:cases.append('没有这类实际案例。')
        for p in selected:
            i=p['trace_id'];b=base[i];f=ft[i];t=traces[i]
            cases+=[f'### {i}', '', f"框架 {p['subset']}；任务组 {p['group_id']}。",'',
                '任务：'+t['task_query'][:500].replace('\n',' '),'',
                f"ZS：{b['pred_agent_id']} / {b['pred_step_id']}；FT：{f['pred_agent_id']} / {f['pred_step_id']}。",
                f"标注 Agent {f['gold_agent_ids']}；可接受 Step {f['gold_step_ids']}；压缩={f['truncated']}。",'']
            keep={b['pred_step_id'],f['pred_step_id'],*f['gold_step_ids'],t['steps'][-1]['step_id']}
            for s in t['steps']:
                if s['step_id'] in keep:cases+=[f"- {s['step_id']} ({s['agent_id']})：{s['content'][:650].replace(chr(10),' ')}"]
    (ROOT/'reports/P3_FAILURE_CASES.md').write_text('\n'.join(cases)+'\n',encoding='utf-8')
    print('Wrote actual P3 small-pilot report and paired dev cases')


if __name__=='__main__':main()
