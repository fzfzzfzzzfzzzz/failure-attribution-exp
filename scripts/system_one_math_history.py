"""Re-score archived official/native runs separately from new inference."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from system_one_math_report import check, records, save_csv, write_report


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FAMILY = RESULTS / "jev_family_20261203"
D46 = RESULTS / "system_one_d46_20261203"
D123 = RESULTS / "system_one_d123_20261202"
RECOVERY = RESULTS / "system_one_recovery_20261202"
NAMES = dict(kev4b="Kev-4B", kev9b="Kev-9B", jeff="Jeff-1.1-Qwen-4B", clef="Clef-Flash-9B")
FILES = {}


def read(path):
    FILES[str(path.relative_to(ROOT).as_posix())] = hashlib.sha256(path.read_bytes()).hexdigest()
    return list(records(path))


def by_key(rows, keys=("dataset","qid")):
    out = {tuple(r[k] for k in keys):r for r in rows}
    if len(out)!=len(rows):
        raise ValueError("Repeated archive key")
    return out


def normalize(public, labels, model, mode, panel, prediction, *, order=None, probs=None, logits=None, **kw):
    ids = [c["id"] for c in public["candidates"]]
    if order is not None and ids!=order:
        raise ValueError(f"Candidate order changed for {public['qid']}")
    if len(labels["gold"]) != 1:
        raise ValueError("Multi-gold item reached single-choice scoring")
    if logits is not None:
        scores = [math.exp(x-max(logits)) for x in logits]
        probs = [x/sum(scores) for x in scores]
    elif isinstance(probs,dict):
        probs = [probs[k] for k in ids]
    dataset = public["dataset"]
    group = {"AQuA-RAT":"native_math","CommonsenseQA":"control"}.get(dataset,"controlled")
    choices = [c.get("text",c.get("description")) for c in public["candidates"]]
    return check(dict(item_id=public.get("row_id",public["qid"]), base_id=public.get("base_id",public["qid"]),
                      model=model, mode=mode, benchmark=f"{dataset} ({panel})", group=group, option_ids=ids,
                      choices=choices, gold=ids.index(labels["gold"][0]), pred=ids.index(prediction) if prediction is not None else None,
                      probs=probs, depth=public.get("depth"), **kw))


def family():
    pub = by_key(read(FAMILY/"public.jsonl"))
    labels = by_key(read(FAMILY/"scoring_key.jsonl"))
    scored = by_key(read(FAMILY/"scored.jsonl"))
    out=[]
    who=[]
    for m,name in NAMES.items():
        raw=by_key(read(FAMILY/m/"predictions.jsonl")) if m!="kev4b" else None
        for uid,p in pub.items():
            target=labels[uid]
            ids=[c["id"] for c in p["candidates"]]
            if raw is None:
                choice, probs = target["kev_choice"],target["kev_probs"]
            else:
                r=raw[uid]
                if r["ids"]!=ids:
                    raise ValueError(f"Archive order mismatch {uid}")
                probs=r["probabilities"]
                if isinstance(probs, dict):
                    probs=[probs[k] for k in ids]
                choice=r.get("choice",r.get("prediction",ids[probs.index(max(probs))]))
            prev=scored[uid]["models"][m]
            if choice!=prev["choice"] or int(choice in target["gold"])!=prev["correct"]:
                raise ValueError(f"Family comparison failed {uid}, {m}")
            if uid[0]=="Who&When-Pro":
                who.append({"model":name, "qid":uid[1], "task":target["group"],"prediction":choice,
                            "gold_steps":"|".join(target["gold"]), "step_correct":choice in target["gold"]})
                continue
            out.append(normalize(p,target,name,"decision","family",choice,probs=probs,stratum=p["panel"]))
    return out, who


def register():
    pub=by_key(read(D46/"public.jsonl"),("qid","cut","condition"))
    labels=by_key(read(D46/"labels.jsonl"),("qid",))
    out=[]
    checks=Counter()
    # 4B's same-GPU replay matched the original on every logit and shares a
    # physical card with 9B. The 27B run shards its weights over three cards.
    setups={}
    for folder in ("kev4_same_gpu","kev9","kev27"):
        identity=json.loads((D46/folder/"setup.json").read_bytes())["identity"]
        setups[folder]=identity
        proto=f"D46 | BF16+FP32 head | warm singleton | {identity.get('gpu_uuid','3 x RTX3090 sharded')}"
        raw=[r for r in read(D46/folder/"predictions.jsonl") if r["method"]=="native"]
        indexed=by_key(raw,("qid","cut","condition"))
        if indexed.keys()!=pub.keys():
            raise ValueError(f"Incomplete D46 panel {folder}")
        if folder=="kev4_same_gpu":
            first=by_key([r for r in read(D46/"kev4/predictions.jsonl") if r["method"]=="native"],("qid","cut","condition"))
            if any(first[k]["logits"]!=r["logits"] for k,r in indexed.items()):
                raise ValueError("4B timing replay differs from primary logits")
        for key,r in indexed.items():
            p=pub[key]
            lab=labels[(r["qid"],)]
            row=normalize(p,lab,r["model"],"decision","D46",r["prediction"],order=r["order"],logits=r["logits"],
                          shape=r["task"],variant="original" if r["condition"]=="none" else r["condition"],
                          remaining_steps=r["remaining_depth"],latency_ms=r["seconds"]*1000,protocol=proto)
            out.append(row)
            checks[r["model"],r["task"],r["depth"],r["cut"],r["condition"]] += row["ok"]
    with (D46/"analysis/accuracy.csv").open(encoding="utf-8-sig",newline="") as f:
        expected={(r["model"],r["task"],int(r["depth"]),int(r["cut"]),r["condition"]):int(float(r["correct"]))
                  for r in csv.DictReader(f) if r["method"]=="native"}
    if dict(checks)!=expected or setups["kev4_same_gpu"]["gpu_uuid"]!=setups["kev9"]["gpu_uuid"]:
        raise ValueError("D46 archive/timing cross-check failed")
    return out


def d123():
    out=[]
    refs=by_key(read(D123/"reference/predictions.jsonl"))
    for part in ("confirm","variants_confirm","real_confirm"):
        pub=by_key(read(D123/f"{part}.jsonl"))
        labs=by_key(read(D123/"labels"/f"{part}.jsonl"))
        pm=by_key(read(D123/"train/predictions"/part/"synth_M0_s0.jsonl"))
        for uid,p in pub.items():
            r=pm[uid]
            if r["method"]!="M0" or r["K_test"]!=0 or r["native_logits"]!=r["logits"] or r["checkpoint_sha256"] is not None:
                raise ValueError("Expected only unmodified M0 predictions")
            var={"permute":"reverse","drop":"drop_one"}.get(p.get("variant"),p.get("variant","original"))
            if var=="rename":
                continue
            attrs={"shape":"chain" if p.get("depth") else None,"variant":var}
            out.append(normalize(p,labs[uid],"Kev-4B","decision","D123",r["prediction"],
                                 logits=r["logits"],order=r["order"],**attrs))
            if uid in refs:
                lm=refs.pop(uid)
                out.append(normalize(p,labs[uid],"Qwen3.5-4B-Base","generation-1536","D123",lm["prediction"],
                    order=lm["order"],output_tokens=lm["output_tokens"],**attrs))
    if refs:
        raise ValueError("Unmatched reference rows")
    return out


def earlier_baselines():
    modes={"E0":"decision","E1":"option-logits","E2":"generation-640",
           "E2-CoT":"explicit-CoT-640","E2-long":"generation-1536"}
    out=[]
    for panel,tag in [("confirmation","confirmation48"),("panel","recovery16")]:
        pub=by_key(read(RECOVERY/f"{panel}.jsonl"))
        labs=by_key(read(RECOVERY/f"{panel}_labels.jsonl"))
        inputs=["confirmation_native/predictions.jsonl","confirmation_lm/predictions.jsonl"] if panel=="confirmation" else [
            "native/predictions.jsonl","lm/base.jsonl","lm/long.jsonl"]
        for path in inputs:
            for r in read(RECOVERY/path):
                m=r["method"]
                if m not in modes or r["dataset"]=="Who&When-Pro":
                    continue
                uid=r["dataset"],r["qid"]
                out.append(normalize(pub[uid],labs[uid],"Kev-4B" if m=="E0" else "Qwen3.5-4B-Base",modes[m],
                    tag,r["prediction"],order=r["order"],probs=r.get("probabilities"),stratum=r.get("split"),
                    output_tokens=r.get("output_tokens")))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=RESULTS/"system_one_math_20261203/history")
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True, exist_ok=True)
    rows,who=family()
    rows.extend(register())
    rows.extend(d123())
    rows.extend(earlier_baselines())
    save_csv(out/"who_steps.csv",who)
    normalized=out/"predictions.jsonl"
    with normalized.open("w",encoding="utf-8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps({k:v for k,v in row.items() if k not in ("ok","pred_id","gold_id")},ensure_ascii=False)+"\n")
    write_report(rows,out,"历史官方模型推理记录复算")
    with (out/"report.md").open("a",encoding="utf-8") as f:
        f.write("""
## 归档来源与交叉核验

family 面板取自既有 AQuA-RAT 和 CommonsenseQA 官方训练划分各 88 题及 16 道寄存器题。四模型的原始选择与逐题判分均已和历史记录交叉核验。78 条 Who&When-Pro 开发轨迹含多正确步骤，按原多标注计分，四模型的步骤命中数见下表。[训练划分与权重版本](../../../reports/JEV_FAMILY_20261203.md) · [Who&When 逐题复算](who_steps.csv)

| 模型 | 命中步骤 | 轨迹数 |
|---|---:|---:|
""")
        for model in NAMES.values():
            block=[r for r in who if r["model"]==model]
            f.write(f"| {model} | {sum(r['step_correct'] for r in block)} | {len(block)} |\n")
        f.write("""
D46 有 120 道程序和 220 个切面，按题复算 4B、9B 和 27B 的全部原生状态干预。每个模型的每个条件正确数均与归档准确率表一致。4B 采用与 9B 同一张 3090 的重放，逐题 logits 与主运行完全一致。27B 采用三卡分层推理。4B/9B/27B 均用 T=1，后者用官方 v1-lora。[权重、各切面和计时协议](../../../reports/SYSTEM_ONE_D4_D6_20261203.md)

D123 只复算原生指针头及匹配底座的贪心生成。确认集共有 256 道程序，生成只覆盖其中预选的 32 道。AQuA 和常识题来自另一批官方训练分区留出，各 32 题。有 20 道基础程序同时具备逆序、删一错项的变体。recovery16 含早期开发和留出数学题各 8 道；confirmation48 为早期的 48 道确认题。后两个面板与 family 中的题有重合，分别列出。常规生成提示没有强制关闭裸底座的思考，explicit-CoT 行使用显式推理提示；640/1536 表示生成上限。confirmation48 的 640-token 结果截取同一条长生成轨迹。候选概率只在原始记录有完整分布时收录，生成批次均摊耗时未用于单题延迟排名。[D123 面板与生成协议](../../../reports/SYSTEM_ONE_D1_D3_20261202.md) · [早期底座对照](../../../reports/SYSTEM_ONE_REASONING_RECOVERY_20261202.md)

各历史面板的抽样及计时协议不同，原生数学的跨面板宏平均仅供本次新跑的统一面板使用。历史模型比较请查看各面板逐项配对结果。历史推理未投入本轮 GPU 成本。[复算输入哈希](archive_sources.json) · [统一逐题记录](predictions.jsonl)
""")
    (out/"archive_sources.json").write_text(json.dumps(FILES,indent=2),encoding="utf-8")
    print(f"{len(rows)} single-answer records and {len(who)} multi-gold Who&When decisions")


if __name__=="__main__":
    main()
