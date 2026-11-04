"""Final reviewable export: actual native predictions + explicit scoring erratum."""
import collections
import csv
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from fa_exp.eval.score import summary


def main():
    pipeline=read_json(ROOT/"results/p1_pipeline_status.json")
    assert pipeline['status']=='completed'
    version=pipeline['primary_version'];source=ROOT/f'results/p1_ww_locked_{version}'
    canonical=read_json(source/'metrics_actor_ids.json');frozen=read_json(source/'metrics.json')
    identity=read_json(ROOT/'results/p1_agent_identity_audit.json')
    provenance=read_json(ROOT/'results/p1_request_provenance_audit.json')
    robustness=read_json(ROOT/'results/p1_candidate_order_robustness.json')
    rows=list(read_jsonl(source/'scored_predictions_actor_ids.jsonl'))
    out=ROOT/'results/p1_kev_zeroshot_final';out.mkdir(exist_ok=True)
    copies={'predictions_actor_ids.jsonl':'predictions.jsonl','predictions.jsonl':'inference_predictions_original.jsonl',
        'scored_predictions_actor_ids.jsonl':'scored_predictions.jsonl','metrics_actor_ids.json':'metrics.json',
        'metrics.json':'metrics_frozen_raw_roles.json','cases_top_errors_actor_ids.csv':'cases_top_errors.csv',
        'runtime.csv':'runtime.csv','request_manifest.jsonl':'request_manifest.jsonl','run_manifest.json':'inference_run_manifest.json',
        'warmup.json':'warmup.json','service_metadata.json':'service_metadata.json'}
    for src,dst in copies.items():shutil.copy2(source/src,out/dst)
    raw_rows=list(read_jsonl(source/'predictions.jsonl'))
    reserved={r['trace_id']:max((q['response']['measurement']['peak_reserved_mb'] for q in r['request_records'] if 'response' in q),default=None) for r in raw_rows}
    peak_reserved=max(v for v in reserved.values() if v is not None)
    shutil.copy2(source/'runtime.csv',out/'runtime_original.csv')
    with (source/'runtime.csv').open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f);runtime_rows=list(reader);runtime_fields=reader.fieldnames+['peak_reserved_mib']
    with (out/'runtime.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=runtime_fields);writer.writeheader()
        writer.writerows({**r,'peak_reserved_mib':reserved[r['trace_id']]} for r in runtime_rows)
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['scoring_scope','subset','n','valid','agent_correct','step_correct','joint_correct','agent_accuracy','step_accuracy','joint_accuracy','latency_p50_ms','latency_p95_ms','peak_allocated_mib','peak_reserved_mib']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for scope,metrics in [('posthoc_public_sender_identity',canonical),('frozen_raw_roles',frozen)]:
            for name,g in [('overall',metrics['overall']),*metrics['by_subset'].items()]:
                writer.writerow(dict(scoring_scope=scope,subset=name,n=g['n'],valid=g['valid'],
                    **{a+'_correct':round(g[a+'_accuracy']*g['n']) for a in ['agent','step','joint']},
                    **{a+'_accuracy':g[a+'_accuracy'] for a in ['agent','step','joint']},
                    latency_p50_ms=g['latency_ms']['p50'],latency_p95_ms=g['latency_ms']['p95'],
                    peak_allocated_mib=g['peak_vram_mb'],peak_reserved_mib=peak_reserved))
    shutil.copytree(source/'requests',out/'requests',dirs_exist_ok=True)
    shutil.copy2(ROOT/f'configs/p1_dev_{version}.yaml' if version!='v1' else ROOT/'configs/p1_kev_zeroshot.yaml',ROOT/'configs/p1_selected.yaml')
    shutil.copy2(ROOT/'configs/p1_selected.yaml',out/'config.yaml')
    from fa_exp.prompts.build import INSTRUCTIONS
    (out/'prompt_template.txt').write_text(INSTRUCTIONS[version]+'\n',encoding='utf-8')
    write_json(out/'experiment_manifest.json',dict(status='completed_actual_inference_with_explicit_offline_actor_identity_correction',
        source_directory=str(source.relative_to(ROOT)),inference_predictions_sha256=sha256_file(source/'predictions.jsonl'),
        derived_predictions_sha256=sha256_file(out/'predictions.jsonl'),posthoc_metric_correction=True,actor_rule=identity['rule_version'],
        test_data_modified=False,additional_model_requests_for_correction=0,primary_candidate_order='original',
        model_revision='6cfce5c2fa4b4bd64026336ab649c5ca78857d52',fine_tuning_executed=False))
    buckets={k:summary([r for r in rows if r.get('length_bucket')==k]) for k in sorted({r.get('length_bucket') for r in rows})}
    diag=read_json(ROOT/'results/p1_summary.json')['diagnostics']
    cfg=read_json(source/'run_manifest.json');kernel=read_json(ROOT/'results/environment/kernel_environment.json')
    lines=['# P1 Kev-4B Zero-shot — 实际结果与映射审计','',
        '**P0/P1 已实际完成。未进行微调。** 原版 184 条全部有效；无排除、无超时、无 OOM。','',
        '## 结果口径：必须同时保留的评测修正','',
        '模型完成后复核发现，原冻结解码器将日志 role 直接当作 Agent ID，误把 `Orchestrator (thought)` 和 `Orchestrator (-> receiver)` 当成不同 Agent。这里补充固定的公开发送者规则：两类标签均映射为 Orchestrator，接收者不会成为该步骤的执行者。它只修正离线身份解码，不改任何轨迹、标签、候选、选步、Prompt、概率或时间，也没有额外模型请求。','',
        '这是**后验评测映射修正**，不是预注册规则；原冻结口径完整保留，不能隐去。原版官方 evaluate.py 的 Agent 包含匹配也能接受装饰标签，但还会误匹配路由中的接收者，本报告不使用该更宽松规则。Step 始终严格相等，不采用子串匹配。','',
        '|口径 / 原序 184 条|Agent Accuracy|Step Accuracy|Joint Accuracy|','|---|---:|---:|---:|',
        f"|公开执行者身份（修正后）|{canonical['overall']['agent_accuracy']:.2%}|{canonical['overall']['step_accuracy']:.2%}|{canonical['overall']['joint_accuracy']:.2%}|",
        f"|冻结的原始 role 字符串（完整保留）|{frozen['overall']['agent_accuracy']:.2%}|{frozen['overall']['step_accuracy']:.2%}|{frozen['overall']['joint_accuracy']:.2%}|",'',
        '修正后的原序结果为本报告的身份语义口径；引用时应注明这一后验映射修正。原协议下的主结果仍可在 metrics_frozen_raw_roles.json 独立复核。','',
        '## 子集与覆盖率','', '|子集|总量 / 有效 / 排除|Agent|Step|Joint|','|---|---|---:|---:|---:|']
    for name,g in [('Micro overall',canonical['overall']),*canonical['by_subset'].items()]:
        lines.append(f"|{name}|{g['n']} / {g['valid']} / 0|{g['agent_accuracy']:.2%}|{g['step_accuracy']:.2%}|{g['joint_accuracy']:.2%}|")
    lines += ['',f"修正后两子集 macro：{canonical['subset_macro']}。95% bootstrap CI（2,000 次，seed 42，各轴使用同一组轨迹重采样索引）：{canonical['ci95']}。raw role 表面不一致 24 条，其中 18 条可由该公开身份规则解释；仍有 6 条 Agent/Step 归属不一致，均未修改、移位或排除。详见 p1_agent_identity_audit.json。",'',
        '## Dev 验证与配置冻结','',
        'Pro text 6,257 条中，多 Agent 主数据为 1,748 条；训练 1,185 / dev 140 / test 132 / 框架留出 279 / 原版任务近重复隔离 12，辅助单 Agent/单执行者 4,509 条。MathChat 按官方口径属单 Agent；初次误计入的开发推理完整归档，不参与最终 Prompt 选择。该修正在原版测试前完成。','',
        '正确口径的 20-dev smoke 全部返回合法 choice/probabilities，token 计数与原生编码一致，无 OOM/超时；四个多 Agent 框架各 5 条。最终自动测试 40 项通过，1 项可选 Landlock 测试因旧内核跳过；新增身份解码与 bootstrap 一致性测试均实际通过。','',
        '三个预声明 Prompt 各运行相同的 100-dev，Joint 为 v1 31%、v2 25%、v3 34%；故冻结 v3，seed 42、完整配置和源码哈希。思考/路由别名修正不适用于 Pro 的实际 agent 字段，不改变该选择。没有读取原版标签来选择 Prompt 或参数。','',
        '## 延迟、显存、实际输入','',
        f"lab151，单张 GPU 0 / {kernel['gpu']}，BF16，单并发；原生 /v1/systemone choice。CUDA graphs、可选 fused kernels、prefix cache 均关闭。kernel/依赖版本见 results/environment。",'',
        f"原序端到端延迟 p50={canonical['overall']['latency_ms']['p50']/1000:.3f}s，p95={canonical['overall']['latency_ms']['p95']/1000:.3f}s；逐轨迹总计 {diag['primary_e2e_seconds']:.3f}s；CUDA 同步后的模型计算合计 {diag['primary_model_compute_seconds']:.3f} GPU-seconds。warmup 单列，不进入分位数。",'',
        f"CUDA 峰值已分配显存 {canonical['overall']['peak_vram_mb']:.2f} MiB（{canonical['overall']['peak_vram_mb']/1024:.3f} GiB），峰值 reserved={peak_reserved:.2f} MiB（{peak_reserved/1024:.3f} GiB）。reserved 包含 PyTorch 缓存。字段名 peak_vram_mb 沿用旧 schema，数值单位为 MiB；不等于 nvidia-smi 整卡占用。",'',
        '|输入长度桶|N|Agent|Step|Joint|','|---|---:|---:|---:|---:|']
    for name,g in buckets.items():lines.append(f"|{name}|{g['n']}|{g['agent_accuracy']:.2%}|{g['step_accuracy']:.2%}|{g['joint_accuracy']:.2%}|")
    lines += ['', '全部步骤 ID、公开执行者标签和时间顺序保留；超过 8K 采用预先固定、与标签无关的 head/tail/error-line 压缩。逐字段截断、完整/实际 tokens、原始 native response 均已保存；184 条候选均不超过 255，分层策略未在该测试集触发。', '',
        '## 固定候选排列稳健性','', '|排列|Agent（身份修正）|Step|Joint|','|---|---:|---:|---:|']
    for r in identity['order_results']:lines.append(f"|{'原序，主结果' if r['order_seed'] is None else 'shuffle seed '+str(r['order_seed'])}|{r['agent_accuracy']:.2%}|{r['step_accuracy']:.2%}|{r['joint_accuracy']:.2%}|")
    lines += ['', '两次打乱相对原序的 Step 预测翻转率为 33.70% / 35.33%，Step 准确率差的按轨迹配对 bootstrap CI 均覆盖零。Agent/Joint 的独立配对结果另存 p1_candidate_order_robustness_actor_ids.json，不把所有指标笼统称为无差异。不同排列的公开 state 经逐条 SHA256 验证完全相同。没有用较高的一次替代原序主结果。', '',
        '初始 prompt_hash 使用排序键的内容哈希，对候选字典顺序不敏感；因此保留其历史值，并补充 request_manifest.jsonl 的实际 HTTP 请求体 SHA256 与明确 candidate_order。没有重写任何模型输出。', '',
        '## 文献参照：不是本机复现','',
        '[EMFA Table 1 与实验设置](https://arxiv.org/html/2610.11600v1) 使用 GPT-4o，结果为三次独立运行平均，默认不输入任务标准答案。', '',
        '|文献方法|子集|Agent|Step|Joint|','|---|---|---:|---:|---|',
        '|EMFA / GPT-4o（引用）|Hand-Crafted|74.14%|32.76%|未报告|',
        '|EMFA / GPT-4o（引用）|Algorithm-Generated|66.67%|50.00%|未报告|', '',
        '当前结果不足以支持 Kev-4B 已能可靠执行失败定位。该比较有模型、训练和输入长度差异，不能推出架构的因果优势，也不能作跨硬件速度优劣结论。', '',
        '## 失败案例与后续决定','',
        '成功/失败各 5 例及传播链见 FAILURE_CASES.md。主要可见模式包括错把后续症状/终止当源头、未追溯错误事实或模拟数据的引入，以及长轨迹压缩后的证据缺失。模型本身只返回选择概率，文字解释是离线分析。没有重放修复，不能将定位指标表述为任务恢复率。', '',
        'P2–P5 均未运行，也没有微调。建议下一轮先做同输入/候选/预算的 Qwen 对照，并预注册顺序稳健性和公开 Agent 身份规则；不要在已经读取的原版测试集上反复改 Prompt 后再宣称新的锁定结果。', '',
        '## 可复核产物与环境限制','',
        '统一导出：results/p1_kev_zeroshot_final/。predictions.jsonl 是明确标记 derived_offline 的身份解码结果；inference_predictions_original.jsonl 是逐字节原始预测。配置、Prompt、完整请求、顺序敏感哈希、逐条概率、评分、错误 CSV、runtime.csv 和原冻结口径均保留。', '',
        f"实验源码 commit：{cfg.get('code_revision')}；源码哈希 {cfg['source_hash']}；配置哈希 {cfg['identity']['config_hash']}。Kev 6cfce5c2fa4b4bd64026336ab649c5ca78857d52；底座 1001bb4d826a52d1f399e183466143f4da7b741b；上游 Kev 源码 2074cc44256200bb37540103fa4572901faa10f3。",'',
        '本机 WSL 的 HCS/0x800705aa 与下载失败日志保留；最终实验实际在用户指定 lab151 完成。该主机旧内核无 Landlock；推理 Python 文件 API 拒绝读取 private_labels/raw/reports，输入另经白名单重建。没有将此表述成内核沙箱。']
    frozen_report=ROOT/'reports/P1_ZERO_SHOT_FROZEN_ROLE.md'
    if not frozen_report.exists():shutil.copy2(ROOT/'reports/P1_ZERO_SHOT.md',frozen_report)
    (ROOT/'reports/P1_ZERO_SHOT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(out)


if __name__=='__main__':main()
