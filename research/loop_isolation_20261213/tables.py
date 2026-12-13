"""Rebuild the supplementary tables from sealed evaluation outputs."""
import csv,json
from pathlib import Path
H=Path(__file__).resolve().parent
def read(path):
    with (H/path).open(encoding="utf-8-sig") as f: return list(csv.DictReader(f))
rows=read("routing/summary.csv")
frozen={s:read("frozen/eval/"+s+"/summary.csv") for s in ("ww","dev","test","framework_holdout")}
methods={"native":"普通 KEV","tree":"冻结树形","first":"总选第一步","last":"总选最后一步","position":"训练位置众数",
      "loop2":"冻结决策节点 2 轮","loop4":"冻结决策节点 4 轮","raw2":"冻结决策节点 2 轮无阻尼",
      "context":"冻结纯前缀查询","singleton":"冻结逐项单独决策","anchor":"冻结固定参照",
      "pointer":"微调公共指针","context_swap":"公共指针训练后换纯前缀","isolated":"微调独立指针",
      "plain_shared":"简单公共读出","plain_ind":"简单独立读出",
      "shared1":"公共证据 1 轮","shared3":"公共证据 3 轮","ind1":"独立证据 1 轮","ind3":"独立证据 3 轮",
      "untied3":"独立 3 轮不共享参数","trace3":"只读原文 3 轮","forward":"按时间正向累积","reverse":"反向累积",
      "direct_joint":"仅原文，交集监督","forward_joint":"正向累积，交集监督",
      "gate1":"向量距离切换，1 轮","gate3":"向量距离切换，3 轮","gate_shared":"向量距离切换，公共 3 轮"}
cols=[("ww","原版 134"),("dev","开发 134"),("test","测试 132"),("framework_holdout","留出 279"),("extra","压缩 18")]
def table(header,out):
    return "\n".join("| "+" | ".join(row)+" |" for row in [header,["---"]+["---:"]*(len(header)-1)]+out)
def lookup(s,m,target="gold",scope="all",arm="full"):
    d=rows if s=="extra" or m not in ("loop2","loop4","raw2","context","singleton") else frozen[s]
    r,=[r for r in d if r["split"]==s and r["arm"]==arm and r["scope"]==scope and r["target"]==target and r["method"]==m]
    return r
def pct(r): return f'{100*float(r["accuracy"]):.2f}'
def hits(r): return f'{float(r["correct"]):.2f}'.rstrip("0").rstrip(".")
def main():
    out=["# 补充表　各读出版本的完整结果",
      "比例以百分数表示。训练方法先在每条轨迹上平均三个种子的命中指示，再对轨迹取均值。未训练的方法每条只有一个预测。原版、开发、测试、留出、额外压缩轨迹各含 124、65、50、180、16 个任务组。留出含 261 条 MacNet 与 18 条同组 MetaGPT。",
      "## 完整名单，官方可接受步骤",
      table(["方法"]+[n for _,n in cols],[[label]+[pct(lookup(s,m)) for s,_ in cols] for m,label in methods.items()]),
      "## 各种子答对数",
      "每格顺序为 41 / 42 / 43。仅以最后一轮训练的模型评分。",
      table(["模型"]+[n for _,n in cols],[[methods[m]]+[" / ".join(lookup(s,m)["seed"+k] for k in ("41","42","43")) for s,_ in cols] for m in list(methods)[10:]]),
      "## Pro 的补充口径",
      "交集要求所选步骤及其实际执行者都获标注认可。留出分区的官方标签与交集一致。未压缩列与纯 MacNet 列按官方步骤。",
      table(["方法","测试交集 132","测试未压缩 114","留出未压缩 271","纯 MacNet 261"],
        [[methods[m],pct(lookup("test",m,"strict_gold")),pct(lookup("test",m,scope="uncompressed")),
          pct(lookup("framework_holdout",m,scope="uncompressed")),pct(lookup("framework_holdout",m,scope="macnet"))]
          for m in (*list(methods)[:5],*list(methods)[10:])]),
      "## 原版真实短名单命中数",
      "每个筛选器均为 134 条，合计 536 份但只有 134 条轨迹。普通 KEV 和 D 树形重算读取真实短名单。其余各行限制全表分数到同一批名单，独立读出和公共指针的再计算另见干扰检验。",
      table(["方法","Hybrid","MASPrism","TRIAGE","依赖追查","合计"],
        [[methods.get(m,"D 树形重算")]+[hits(lookup("ww",m,arm=a)) for a in ("hybrid","masprism_top3","triage","dependency","pooled")]
         for m in ("native","D_tree_C","tree","anchor","pointer","isolated","context_swap","shared3","ind1","ind3","trace3","forward")])]
    (H/"补充表.md").write_bytes(("\n\n".join(out)+"\n").encode())
if __name__=="__main__": main()
