"""Build the P1 summary only from a completed actual pipeline."""
import collections
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fa_exp.io import read_json,read_jsonl,write_json,write_jsonl
from fa_exp.eval.score import summary


def main():
    pipeline=read_json(ROOT/"results/p1_pipeline_status.json")
    if pipeline.get("status")!="completed":raise RuntimeError("P1 is not completed; refusing a completed-results report")
    version=pipeline["primary_version"]
    out=ROOT/f"results/p1_ww_locked_{version}"
    metrics=read_json(out/"metrics.json")
    rows=list(read_jsonl(out/"scored_predictions.jsonl"))
    raw=list(read_jsonl(out/"predictions.jsonl"))
    assert len(raw)==184 and len({r["trace_id"] for r in raw})==184
    assert not any(any(k.startswith("gold_") for k in r) for r in raw)
    manifest=read_json(out/"run_manifest.json")
    comparison=read_json(ROOT/"results/p1_dev_prompt_comparison.json")
    buckets={k:summary([r for r in rows if r.get("length_bucket")==k]) for k in sorted({r.get("length_bucket") for r in rows})}
    orders=[]
    for order in [None,42,43]:
        directory=ROOT/(f"results/p1_ww_locked_{version}"+(f"_order{order}" if order is not None else ""))
        m=read_json(directory/"metrics.json")
        orders.append(dict(order=order,**m["overall"]))
    model_ms=sum(rr["response"]["measurement"]["model_wall_ms"] for r in raw for rr in r["request_records"] if "response" in rr)
    audit=read_json(ROOT/"reports/data_audit.json")
    kernel=read_json(ROOT/"results/environment/kernel_environment.json")
    conflicts=set(audit["who_when"]["inconsistent_gold_pairs"])
    diagnostics=dict(by_length=buckets,candidate_orders=orders,primary_model_compute_seconds=model_ms/1000,
        primary_e2e_seconds=sum(r["latency_ms"] for r in raw)/1000,
        inconsistent_annotations=summary([r for r in rows if r["trace_id"] in conflicts]),
        consistent_annotations=summary([r for r in rows if r["trace_id"] not in conflicts]))
    write_json(ROOT/"results/p1_summary.json",dict(pipeline=pipeline,metrics=metrics,diagnostics=diagnostics,kernel_environment=kernel))
    lines=["# P1 Kev-4B Zero-shot — 实际结果","","**状态：实际执行完成，未进行微调。**","",
        "原版测试 184 条 / 已尝试 184 条 / 排除 0 条。无效输出和超时仍计入分母。20 条 Pro-dev smoke 与三个 Prompt 各 100 条 Pro-dev 比较在锁定测试之前完成，随后冻结配置和源码哈希。","",
        f"主 Prompt：{version}；随机种子 42；原顺序为主结果，另外两种候选排列仅作稳健性补充。","",
        "## 主结果","","|子集|N|有效输出|Agent Accuracy|Step Accuracy|Joint Accuracy|","|---|---:|---:|---:|---:|---:|"]
    for name,g in [("Micro overall",metrics["overall"]),*metrics["by_subset"].items()]:
        lines.append(f"|{name}|{g['n']}|{g['valid']}|{g['agent_accuracy']:.2%}|{g['step_accuracy']:.2%}|{g['joint_accuracy']:.2%}|")
    lines += ["",f"两子集 macro：{metrics['subset_macro']}。按轨迹 bootstrap（2,000 次，seed 42）的 95% CI：{metrics['ci95']}。","",
              "Agent 由同一预测 step 的实际执行者派生；未独立选择 Agent 后拼接结果。原版 24 条 Agent/Step 标注冲突保留原样，未修复或剔除。其诊断分桶仅作解释，不替代 184 条主结果。","",
              "## 实际成本与环境","",f"机器：lab151，单张 GPU 0 / {kernel['gpu']}，单并发；dtype={kernel['dtype']}；attention={kernel['attention']}。","",
              f"主评测模型计算总时长 {model_ms/1000:.3f} GPU-seconds；端到端逐轨迹总计 {diagnostics['primary_e2e_seconds']:.3f} 秒。端到端包含编码、请求落盘、HTTP、模型与解析。warmup 单独保存在 warmup.json，不计入逐轨迹分位数。","",
              f"端到端延迟：{metrics['overall']['latency_ms']}；CUDA 峰值已分配显存：{metrics['overall']['peak_vram_mb']} MiB。legacy 字段名 peak_vram_mb 的单位是 MiB（2^20 bytes）；这是 PyTorch allocation，非整卡 nvidia-smi 总占用。","",
              f"代码 revision：{manifest.get('code_revision')}；源码哈希：{manifest['source_hash']}；配置哈希：{manifest['identity']['config_hash']}。","",
              "Kev revision：6cfce5c2fa4b4bd64026336ab649c5ca78857d52；base revision：1001bb4d826a52d1f399e183466143f4da7b741b；Kev 源码：2074cc44256200bb37540103fa4572901faa10f3。完整依赖和绑定到的 DeltaNet/卷积 kernel 见 results/environment。","",
              f"文件访问隔离：{kernel['isolation']}。该服务器旧内核不支持 Landlock；私有标签由独立离线评分进程读取，推理 Python 文件 API 拒绝读取 private_labels/raw/reports，输入另经字段白名单重建。未将其表述成内核沙箱。","",
              "## 长轨迹","","|桶|N|Agent|Step|Joint|","|---|---:|---:|---:|---:|"]
    for name,g in buckets.items():lines.append(f"|{name}|{g['n']}|{g['agent_accuracy']:.2%}|{g['step_accuracy']:.2%}|{g['joint_accuracy']:.2%}|")
    lines += ["", "所有轨迹保留步骤 ID / Agent / 时间顺序；统一 head/tail/error-line 压缩，与标签无关。完整/使用 token 数和每个被裁切字段保存在预测 request_records 中。候选数均未超 255；分层策略没有在该原版测试集触发。","",
              "## 候选排列稳健性（不选择最佳一次替换主结果）","","|排列|N|Agent|Step|Joint|","|---|---:|---:|---:|---:|"]
    for r in orders:lines.append(f"|{'原序（主）' if r['order'] is None else 'shuffle seed '+str(r['order'])}|{r['n']}|{r['agent_accuracy']:.2%}|{r['step_accuracy']:.2%}|{r['joint_accuracy']:.2%}|")
    lines += ["", "## Dev Prompt 比较","","|Prompt|Dev N|Joint|预测首/末步次数|","|---|---:|---:|---|"]
    for r in comparison:lines.append(f"|{r['version']}|100|{r['joint']:.2%}|{r['position_counts']}|")
    lines += ["", "## 文献参照，非本机复现","",
        "[EMFA 论文 Table 1 / 实验设置](https://arxiv.org/html/2610.11600v1) 报告 GPT-4o、三次独立运行平均、默认不使用任务标准答案。这里只引用其数值；没有运行 EMFA，也不作跨硬件速度比较。","",
        "|文献方法|子集|Agent|Step|Joint|","|---|---|---:|---:|---|",
        "|EMFA / GPT-4o（文献）|Hand-Crafted|74.14%|32.76%|未报告|",
        "|EMFA / GPT-4o（文献）|Algorithm-Generated|66.67%|50.00%|未报告|","",
        "本次 Kev 和文献的模型、训练与输入处理不同，不能将差异解释为架构的因果优势。定位指标也不等于任务修复成功率。","",
        "## 案例与下一步","",
        "成功/失败各最多 5 例的实际步骤、上下文和离线标注见 FAILURE_CASES.md；所有误判见 cases_top_errors.csv。模型只给 choice 概率，不会生成错误原因，任何因果说明均为离线分析。","",
        "P2–P5 未执行。先据本轮真实误差、长轨迹和候选顺序敏感性决定是否推进 Qwen 对照或微调；训练配置仍禁用。"]
    (ROOT/"reports/P1_ZERO_SHOT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    traces={t['trace_id']:t for t in read_jsonl(ROOT/'data/processed/traces.jsonl')}
    labels={r['trace_id']:r for r in read_jsonl(ROOT/'data/private_labels/labels.jsonl')}
    cases=[]
    for ok in [True,False]:
        pool=[x for x in rows if x['joint_correct']==ok]
        selected_cases=[]
        if not ok:
            conflict_case=next((r for r in pool if r['step_correct'] and not r['agent_correct']),None)
            if conflict_case:selected_cases.append(conflict_case)
            long_case=next((r for r in pool if r.get('length_bucket')=='long_over_8k' and r not in selected_cases),None)
            if long_case:selected_cases.append(long_case)
        for subset in ['handcrafted','algorithm_generated']:
            for r in [r for r in pool if r['subset']==subset][:2]:
                if r not in selected_cases and len(selected_cases)<5:selected_cases.append(r)
        for r in pool:
            if r not in selected_cases and len(selected_cases)<5:selected_cases.append(r)
        for r in selected_cases:
            t=traces[r['trace_id']]
            selected={r.get('pred_step_id'),*r['gold_step_ids']}
            indices={i for i,s in enumerate(t['steps']) if s['step_id'] in selected}
            neighbors={j for i in indices for j in [i-1,i,i+1] if 0<=j<len(t['steps'])}
            cases.append(dict(trace_id=r['trace_id'],success=ok,task_query=t['task_query'],prediction=r,
                relevant_steps=[s for i,s in enumerate(t['steps']) if i in neighbors],terminal=t['steps'][-1],
                annotation_reason=labels[r['trace_id']].get('raw_label',{}).get('mistake_reason')))
    write_jsonl(ROOT/'results/p1_cases_for_review.jsonl',cases)
    print(ROOT/'reports/P1_ZERO_SHOT.md')


if __name__=='__main__':main()
