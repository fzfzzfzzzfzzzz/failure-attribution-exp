"""Render only completed, actually measured P2 comparisons."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from fa_exp.io import read_json


def main():
    c=read_json(ROOT/'results/p2_comparison/comparison.json');assert c['status']=='completed_actual_p2'
    m=c['model_metrics'];freeze=read_json(ROOT/'data/splits/p2_protocol_freeze.json')
    machine=read_json(ROOT/'results/environment/p2_machine.json');audit=read_json(ROOT/'results/p2_inputs/input_audit_summary.json')
    groups=read_json(ROOT/'results/p2_comparison/case_groups.json')
    tests=(ROOT/'results/environment/pytest_p2.log').read_text().strip().splitlines()[-1]
    after=read_json(ROOT/'results/environment/p2_gpu_after.json');assert not after['own_live_children']
    lines=['# P2 Qwen3.5-4B 与 Kev-4B 公平对照：实际结果','',
        '交付日期：2026-11-05（Asia/Shanghai）；实验目录日期 20261104 为准备启动日期。','',
        '**实际完成两模型各 20 条非测试 smoke，再完成两模型各 184 条原序正式推理。未微调，未启动 P3–P5。**','',
        '## 主结果：同机、同卡、同输入','',
        'P1 的 Agent 日志别名修正仍标为后验修正；P2 开始前已经固定相同的公开发送者身份规则，统一用于两模型。仅将 Orchestrator (thought)/(-> receiver) 归并到发送者 Orchestrator，不把接收者算作执行者。标签、步骤和分母不变，Step 严格相等。原版仍有 6 条独立 Agent 标签与 gold step 执行者不一致，全部保留，因此 Step 对但 Joint 错可能由该标注归属冲突造成。','',
        '|方法|子集|N / 有效|Agent Accuracy|Step Accuracy|Joint Accuracy|','|---|---|---:|---:|---:|---:|']
    for method,name in [('kev','Kev-4B / 同卡补测'),('qwen','Qwen3.5-4B / 无 thinking')]:
        for subset,g in [('overall',m[method]['overall']),*m[method]['by_subset'].items()]:
            lines.append(f"|{name}|{subset}|{g['n']} / {g['valid']}|{g['agent_accuracy']:.2%}|{g['step_accuracy']:.2%}|{g['joint_accuracy']:.2%}|")
    h=c['p1_historical']['overall']
    lines += ['',f"历史 P1（lab151）公开身份口径 Agent / Step / Joint = {h['agent_accuracy']:.2%} / {h['step_accuracy']:.2%} / {h['joint_accuracy']:.2%}；冻结 raw-role 口径为 35.33% / 14.67% / 14.13%，仍独立保留。本次 Kev 补测与历史 P1 的选步不同数为 {len(c['matched_kev_step_changes_from_historical'])}，具体 ID 在 comparison.json。补测单独保存，未覆盖原预测。",'',
        '## 配对差异与不确定性','',
        '以同一 trace 为配对单位；下表为 Qwen − Kev（百分点），2,000 次 bootstrap、seed 42。McNemar 为双侧精确二项检验；多个指标未作多重比较校正，不仅凭点估计宣称胜出。','',
        '|指标|差值|95% CI|Qwen 独对 / Kev 独对|McNemar p|','|---|---:|---|---:|---:|']
    for axis,g in c['paired_qwen_minus_kev'].items():
        lines.append(f"|{axis}|{g['point']*100:+.2f}|[{g['low']*100:+.2f}, {g['high']*100:+.2f}]|{g['qwen_only_correct']} / {g['kev_only_correct']}|{g['mcnemar_exact_two_sided_p']:.5g}|")
    lines += ['', '本轮 Step/Joint 的配对区间为正且不跨零，Agent 区间跨零。结论限于该固定协议；Qwen 的定位准确率提升伴随更高延迟，两者仍有大量共同错误。各方法自身的 95% CI、两子集 macro 与按长度桶统计完整保存在 metrics.json。', '',
        '## 实际延迟与显存','',
        '本次两模型都在 lab158 的物理 GPU 0（RTX 3090 24 GiB）按顺序运行，单并发，BF16、SDPA、可选 fused kernels 与跨请求 prefix cache 关闭。Qwen 使用单次生成内的 KV cache。预热记录单独保存，启动/加载耗时不进入下表；Qwen 加载墙钟另见 metadata，Kev 本轮未单独测量完整加载耗时。', '',
        '|方法|端到端 p50 / p95 (s)|端到端总计 (s)|同步模型调用总计 (s)|峰值 allocated / reserved (GiB)|',
        '|---|---:|---:|---:|---:|']
    for method in ['kev','qwen']:
        g=m[method]['overall'];lat=g['latency_ms']
        lines.append(f"|{method}|{lat['p50']/1000:.3f} / {lat['p95']/1000:.3f}|{lat['sum_all_attempts']/1000:.3f}|{m[method]['model_compute_seconds']:.3f}|{g['peak_vram_mb']/1024:.3f} / {m[method]['peak_reserved_mib']/1024:.3f}|")
    lines += ['',
        '端到端包括同一规则下重建/压缩公开输入、请求文件与序列化、本机 HTTP、模型编码/推理、生成或决策和返回解析。模型调用计时在 CUDA synchronize 之间测墙钟，Qwen 包含自回归循环与约束处理，不是逐 kernel 活动时间。显存是 torch CUDA 峰值，单位由 MiB 换算 GiB；reserved 包含缓存，不等于整卡 nvidia-smi 使用量。', '',
        'Kev 的 usage.output_tokens 是答案序列化计数，不与 Qwen 实际生成 tokens 比较。Qwen 的逐 token 受约束 log-prob 也不是 Kev 的候选概率，两者不合并为同一置信度。', '',
        '## 输入公平性与冻结协议','',
        f"实际审计 {audit['n']} 条（20-dev + 184），Qwen 最多 {audit['qwen_max_tokens']} tokens，Kev 最多 {audit['kev_max_tokens']} tokens，均 ≤ 8,192。184 条公开 state、原 v3 指令、全部候选 ID/描述、候选顺序、每字段压缩与截断记录都与 P1 相同，并核验每条 HTTP 请求体 SHA256。模型专用的 native 控制符与 Qwen 官方 chat 模板不同，但没有给 Qwen 额外证据、窗口或裁剪。",'',
        '初版 Qwen 封装加了冗余 JSON 提示，预检发现个别样本为 8,205 tokens；在任何 P2 推理前移除了冗余封装。最终由有限 JSON 语法提供格式，所有轨迹、问题和候选描述完整保留，未按标签调整。开发前的协议版本留档，不与正式预测混合。', '',
        '沿用 P1 v3 语义指令，没有基于原版测试结果选择 Qwen Prompt、模型或 checkpoint。P1 已做过离线标签/案例分析，不能声称研究者从未见过这些标签；本阶段未将其用于输入或模型选择。标准答案、ground_truth、extras、注入信息和标注解释不输入模型。', '',
        '50 条超长轨迹仍采用预先冻结的 uniform head/tail/error-line 压缩，全部 step ID、执行者和顺序保留；134 条完整放入。没有排除难例，没有候选筛选或 gold 窗口。', '',
        '|长度桶|N|Kev Step / Joint|Qwen Step / Joint|','|---|---:|---:|---:|']
    for bucket,g in m['kev']['by_length'].items():
        q=m['qwen']['by_length'][bucket]
        lines.append(f"|{bucket}|{g['n']}|{g['step_accuracy']:.2%} / {g['joint_accuracy']:.2%}|{q['step_accuracy']:.2%} / {q['joint_accuracy']:.2%}|")
    lines += ['', '## 模型、解码与环境','',
        f"Qwen 固定 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/{freeze['model_revision']}) revision {freeze['model_revision']}；官方 chat_template 的 enable_thinking=False。do_sample=False / num_beams=1，等价贪心而非向不支持的采样配置传 temperature=0。最多生成 32 tokens（含格式/EOS），无自动重试。候选全集构造有限 JSON token trie，输出仅能为其中一个 step_id；合法输出率受语法约束保证，不能据此声称模型天然遵守 JSON。",'',
        '本次只运行无 thinking 的 Q0；允许 thinking 和 Qwen Base 候选评分对照均未运行。Kev 使用原生 /v1/systemone choice、固定 P1 底座/LoRA/决策头，不调用生成式替代。', '',
        '为逐字核验原 P1 请求，Qwen 专用端点接收的兼容 payload 仍保留 model="kev-4b"。该字段不进入 Prompt，也不决定模型路由；/v1/p2/qwen 始终加载固定的 Qwen 指令 checkpoint。返回的 model="qwen3.5-4b"、revision、权重 SHA、模型类名、实际生成 token 与服务器源码哈希单独保存，不能把兼容字段误读为调用 Kev。', '',
        f"主机 {machine['hostname']}；环境完整见 p2_machine.json / requirements-p2-remote.lock.txt。实际自动测试：{tests}。Git 快照 {machine['git']['stdout'].strip()}；P2 推理源码哈希 {freeze['p2_source_hash']}；P1 冻结源码哈希 {freeze['p1_source_hash']}。",'',
        'lab151 启动检查时 8 张卡均被其他人的作业占用，没有停止或修改它们。用户转为授权 lab158。该机外网不稳，公共依赖/权重通过内网与 ModelScope 同名仓库传输；接受权重前逐文件匹配固定 Hugging Face SHA256，传输源不改变模型身份。完整日志/模型清单保留。首次 Qwen 加载被临时目录读取权限拦截，尚未产生样本预测；监督进程已自动清理并核验显存恢复。随后将临时目录限定到项目缓存，在正式预测前重新冻结源码，旧协议、错误日志与释放证据保留。', '',
        '## 失败案例、限制与产物','',
        f"按 Joint：{dict(groups)}。逐条对照见 results/p2_comparison/paired_predictions.csv，人工比较分析见 P2_FAILURE_CASES.md；全部错误、完整概率/生成文本与 token、输入、时长和显存均保留。解释来自离线可观察日志，不是模型生成的推理，也没有进行任务修复回放。",'',
        '结果只能比较这两个已训练模型和解码方法在固定协议下的表现；训练目标、后训练数据与输出接口不同，不能推出架构本身的因果优势。模型预训练是否含 benchmark 无法完全排除。Qwen 此次只运行原序候选，没有伪装成已完成顺序稳健性或多 seed 实验。', '',
        '模型服务由父进程监督：仅终止本实验 Popen 创建的进程组；异常、超时、SIGTERM 和父进程消失均有清理机制。smoke 后释放一次，正式结束后再次核验 own_live_children=[]，GPU 证据见 p2_gpu_after*.json。未触碰其他用户进程。', '',
        '结果目录：results/p2_qwen_ww_locked/、p2_kev_ww_locked/；统一比较 results/p2_comparison/。配置 configs/p2_qwen.yaml；协议 data/splits/p2_protocol_freeze.json；公开输入 results/p2_inputs/。P3–P5 保持未执行，没有微调。']
    (ROOT/'reports/P2_QWEN_COMPARE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Wrote actual P2 report')


if __name__=='__main__':main()
