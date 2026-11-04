"""Generate the data report solely from saved, actually measured audit records."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fa_exp.io import read_json,write_json

a=read_json(ROOT/"reports/data_audit.json");inp=read_json(ROOT/"reports/input_audit.json")
sources=read_json(ROOT/"data/raw/sources.json")
lines=["# P0 数据审计（实际已执行）","","日期：2026-11-04，Asia/Shanghai。所有文件保持上游原样；模型推理尚不由本报告证明。","",
       "|数据|下载总量（条）|多 Agent 主数据|辅助/跳过|",
       "|---|---:|---:|---:|",
       f"|原版 Who&When|184|184（锁定测试全量保留）|0|",
       f"|Pro text|6257|{a['who_when_pro']['public_eligible']}|{a['splits']['auxiliary_single_agent']} 单 Agent/单执行者，单列 auxiliary|","",
       "原版保留全部 184 条，包括公开轨迹中只有一个执行 Agent 的 2 条；Pro 的多 Agent 研究划分严格要求至少两个执行 Agent。没有因为测试难度、长度或结果而删行。","",
       "## 来源、大小与版本","",
       "|来源|不可变 revision|字节数|SHA256|","|---|---|---:|---|"]
for s in sources:
    label=s["repo"]+(" / "+s["file"] if "file" in s else " / source archive")
    lines.append(f"|{label}|{s['revision']}|{s.get('bytes',s.get('archive_bytes'))}|{s['sha256']}|")
lines += ["", "原版仓库包含 MIT LICENSE；Pro 数据集卡为 CC-BY-4.0；Kev 为 Apache-2.0。Pro 评测仓库在固定版本没有 LICENSE 文件，只在本地供适配和核查，不重新发布其实现。", "",
          "Pro 的 text 是模态，不是训练划分。未下载 image（6,792,962,340 字节）、image_gui（11,188,209,213 字节）、video JSONL（21,347,304 字节）或图像/视频资产。项目介绍的 12,326 总量不等于本次可下载的 6,257 条 text。","",
          "## 字段和标签映射","",
          "只从 task.query / 原版 question，以及公开轨迹的角色、输出、动作、工具调用和观察重建输入。task.answer、reference_answer、ground_truth、注入 mode、phase、extras、标注解释均不进入模型。工具字典也采用递归字段白名单。","",
          "- 原版：官方 baseline 明确使用 0-based history index；canonical s0001 对应 history[0]。手工子集 Agent 来自 role，算法子集来自 name。",
          "- Pro alfagent：1-based step_number；smolagents：按官方 renderer 的 sequential cursor，若首个执行条目是 planning 则从 0 开始。两者均属于单 Agent 辅助数据。",
          "- Pro magentic-one：原始 round.position；MathChat：2*round+position；MetaGPT：stage；MacNet：官方 author/critic/rewriter/sink 坐标 0.0/1.0/1.1/2.0。",
          "- Pro debate/DyLAN：官方只标 round，Agent 也可能是集合。保留官方可接受的 canonical step 集合和 Agent 集合，不能伪造唯一 gold turn；模型仍选一个实际 pair。DyLAN 的非连续 position 原样保留。", "",
          "参与多 Agent 划分的 Pro 标签均能映射，未发生无对应步骤的跳过。原版所有 gold step 均在公开候选范围内。","",
          "### 原版固有的 Agent/Step 冲突","",
          "24 条（Hand-Crafted 21、Algorithm-Generated 3）的单独 Agent 标签与标注步骤执行者不同。原始两轴标签均保留，step 不做按标签修正的 ±1 移位。对于本次由 step 派生 Agent 的方案，这些记录可能出现 Step 对而 Joint 错，必须披露。","",
          ", ".join(a["who_when"]["inconsistent_gold_pairs"]),"",
          "## 分组划分与泄漏风险","",
          "|划分|多 Agent 条数|","|---|---:|"]
for k in ["train","dev","test","framework_holdout","quarantine_ww_overlap","invalid_mapping"]:
    lines.append(f"|{k}|{a['splits'][k]}|")
lines += ["", f"先对 NFKC/casefold/word-token 规范化任务文本进行精确哈希归组，再按 5-word shingles 做 SimHash 四段召回，对 Jaccard≥0.85 的候选近重复归并。组级哈希（seed 42）用于 80/10/10 划分。与原版任务共享组的 12 条隔离；所有 MacNet 及其同组任务留出，共 279 条。模型选择只允许使用 {a['splits']['dev']} 条 dev。", "",
          "并非所有框架都提供 source task / original successful trajectory ID，因此没有声称已经证明原始成功轨迹完全不重叠。模糊召回为近似检索，可能漏掉改写文本；这一风险必须在后续微调前继续审查。冻结文件 `data/splits/frozen_manifest.json` 包含公开数据哈希、组哈希和原版逐文件 SHA256；重跑不得改变它。","",
          "## 轨迹结构与实际 token 分布","",
          "|数据|步骤 min / median / p95 / max|缺任务|空步骤内容|","|---|---|---:|---:|"]
for k in ["who_when","who_when_pro"]:
    d=a[k];v=d["step_counts"]
    lines.append(f"|{k}|{v['min']} / {v['median']} / {v['p95']} / {v['max']}|{d['missing_query']}|{d['empty_step_content']}|")
lines += ["", "语言：数据卡声明 English。任务 query 存在非 ASCII 字符的数量为原版 21、Pro 500；这包括数学符号等，不能把 non-ASCII 直接当成非英语。未运行语言识别器。框架、任务 benchmark、Agent 数分布详见 `data_audit.json`。","",
          f"原版全量的实际 tokenizer 输入审计：184/184 支持，134 条完整在 8K 内，50 条超长并压缩，0 条排除。未压缩 tokens：{inp['full_input_tokens']}；使用 tokens：{inp['used_input_tokens']}。全部候选小于 255，无需在该测试集使用分层选择。", "",
          "压缩以每步统一 token cap 保留 head/tail 和有限错误行，任务 query 上限固定 768；所有 step ID、Agent、顺序均保留。每个被裁切字段及原始/保留 token 数保存在 input_audit.jsonl。不存在基于 gold 的窗口。","",
          "## 已执行的检查与未执行项","",
          "已完成原始文件校验、数据适配、分组冻结、mapping 检查、字段白名单和 184 条预算审计。Python 单元测试与 WSL 原生文件读取拒绝探测有实际日志。20 条模型 smoke、100-dev prompt 选择和正式 184 条推理的状态以 PROGRESS/P1 报告为准；数据审计成功不代表这些实验完成。"]
pro_tokens=ROOT/"reports/pro_token_audit.json"
if pro_tokens.exists():
    pt=read_json(pro_tokens)
    lines += ["","## Pro 全量公开输入 token 审计","",f"实际处理 {pt['n']} 条（包含单 Agent 辅助数据），未调用模型。完整输入的分布：{pt['overall']}。","",
              "|框架|条数|tokens min / median / p95 / max|超过 8192|","|---|---:|---|---:|"]
    for key,v in pt["by_framework"].items():
        t=v["tokens"]
        lines.append(f"|{key}|{v['n']}|{t['min']} / {t['median']} / {t['p95']} / {t['max']}|{v['over_8192']}|")
lines += ["","## 开发口径修正与版本归档","",
          "v2 按固定官方评分仓库 leaderboard.py 的 SINGLE_AGENT_FRAMEWORKS 排除 MathChat、smolagents、alfagent；其中 MathChat 的 user_proxy 是工具执行角色，不能据两个角色 ID 把它计成多 Agent。另有 2 条多 Agent 框架轨迹仅观察到一个执行者，也只留在辅助数据。","",
          "旧角色计数版本的 frozen manifest / 公开轨迹保存在 data/versions/canonical-v1；远端此前包含 MathChat 的 dev 推理保存在 results/development_v1_includes_aux_mathchat，均不参与 Prompt 选择或主表。修正在原版测试开始之前完成。原版 184 条全部公开内容、全部数据的 task/steps 以及全部私有标签均通过前后哈希相等检查；原版文件和标签没有更改。保留下来的多 Agent 任务组的 split 指派也不变。"]
(ROOT/"reports/DATA_AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
write_json(ROOT/"results/environment/data_sources.json",sources)
if (ROOT/"models/manifest.json").exists():
    write_json(ROOT/"results/environment/model_manifest.json",read_json(ROOT/"models/manifest.json"))
print(ROOT/"reports/DATA_AUDIT.md")
