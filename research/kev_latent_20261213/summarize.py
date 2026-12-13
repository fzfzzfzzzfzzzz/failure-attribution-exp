"""Rebuild the wide tables, audit and paired-contrast figure from sealed outputs."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def records(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    with p.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


SPLITS = ["dev", "test", "framework_holdout", "ww"]


def audit(run):
    manifest = {}
    for d in (run, run/"prefix"):
        lock = load(d/"lock.json")
        for m, w in lock["weights"].items():
            for seed, sha in w.items():
                p = d / "weights" / f"{m}_{seed}.pt"
                assert digest(p) == sha == load(p.with_suffix(".json"))["sha256"]
                manifest[p.name] = sha
    assert len(manifest) == 126
    results = {}
    for s in SPLITS:
        d = run/"eval"/s
        info = load(d/"complete.json")
        assert info["lock"] == digest(run/"lock.json")
        assert info["extra"] == digest(run/"prefix/lock.json")
        assert all(digest(d/name) == h for name,h in info["files"].items())
        stats = load(d/"summary.json")
        assert len(stats) == 54
        cases = {(r["model"],int(r["seed"]),r["qid"]):r for r in records(d/"cases.csv")}
        if s == "test":
            for r in load(run/"compute_cuda.json")["cases"]:
                assert cases[r["model"], r["seed"], r["qid"]]["final"] == r["choice"]
            for r in records(run/"exhaustive.csv"):
                row = cases[r["model"],int(r["seed"]),r["qid"]]
                assert row["final"] == r["before"] and r["removed"] not in row["gold"].split()
        for row in records(d/"diagnostics.csv"):
            m = row["key"].split("_")[0]
            m = "E_plain_adaptive" if m=="E" else m
            assert row["before"] == cases[m,int(row["seed"]),row["qid"]]["final"]
        total = len(cases)
        with gzip.open(d/"scores.jsonl.gz","rt",encoding="utf8") as f:
            for r in map(json.loads,f):
                c = cases.pop((r["model"],r["seed"],r["qid"]))
                assert c["path"].split() == [r["order"][int(np.argmax(z))] for z in r["rounds"]]
                if "delete" in r:
                    assert set(c["gold"].split()) <= set(r["delete"]["order"])
        assert not cases
        results[s] = dict(n=stats["tree"]["n"], models=len(stats), predictions=total,
                          complete=digest(d/"complete.json"))
    return dict(checkpoints=len(manifest), splits=results, gpu_test_replay=1188)


def figure(out, all_pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus":False, "font.size":11, "text.color":"#182c40"})
    fig, axes = plt.subplots(1, 2, figsize=(13.4,4.6), gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(left=.132,right=.98,top=.715,bottom=.22,wspace=.47)
    fig.text(.025,.92,"A4 的优势取决于对照模型和评测分区",fontsize=18,weight="bold")
    fig.text(.026,.84,"横坐标为准确率差（百分点），正值表示 A4 更高。横线为按任务组配对的 95% 置信区间。",fontsize=11,color="#4d6170")
    left = [("test",m,n) for m,n in [("loop","共享两轮"),("loop1","普通单轮"),
              ("A4_r1","A4 单轮"),("untied_matched","非共享窄版"),("flat","无循环适配"),("legacy2","旧读出两轮")]]
    right = [(s,"native",n) for s,n in [("test","Pro 测试"),("framework_holdout","跨框架留出"),("ww","原版回归")]]
    for ax,items,limit,title in zip(axes,[left,right],[(-6,15),(-25,75)],
                          ["同一 Pro 测试集，与监督读出比较","三个分区，均与原生 KEV 比较"]):
        ax.set_title(title,fontsize=12,loc="left",pad=11,color="#273f57",weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e0e6ed",lw=.8)
        ax.axvline(0,color="#61768b",lw=1.1)
        ax.set_xlim(*limit)
        ax.set_ylim(len(items)-.4,-.65)
        for j,(s,m,_) in enumerate(items):
            row = all_pairs[s]["A4",m]
            x,l,h = [float(row[k]) for k in ("delta_pp","low_pp","high_pp")]
            color = "#b45131" if h<0 else "#087666" if l>0 else "#345e90"
            ax.plot([l,h],[j,j],lw=2.3,color=color,solid_capstyle="round")
            ax.scatter([x],[j],s=42,c=color,edgecolors="white",linewidth=.6,zorder=4)
            ax.annotate(f"{x:+.2f}" if abs(x)>.001 else "0.00",(h,j),xytext=(13 if h<0 else 7,0),
                        textcoords="offset points",va="center",color=color,fontsize=10)
        ax.set_yticks(range(len(items)),[x[2] for x in items])
        ax.tick_params(length=0,pad=7,colors="#364b60")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.026,.035,"固定三个种子，按轨迹平均命中。左、右两图区间尺度不同。各比较未作多重校正。",color="#4d6170",fontsize=10)
    with out.open("xb") as f:
        fig.savefig(f,format="png",dpi=155,facecolor="white")
    plt.close(fig)


def main(run, dest):
    verified = audit(run)
    dest.mkdir(exist_ok=True,parents=True)
    data = {s: load(run/"eval"/s/"summary.json") for s in SPLITS}
    by_seed = {s:load(run/"eval"/s/"by_seed.json") for s in SPLITS}
    pairs = {s:{(r["model"],r["baseline"]):r for r in records(run/"eval"/s/"paired.csv")} for s in SPLITS}
    gpu = load(run/"warm_cuda.json")["methods"]
    cpu = load(run/"efficiency_cpu.json")["methods"]
    results = []
    for m in data["test"]:
        g = gpu.get(m,{})
        r = dict(model=m,trainable=g.get("trainable"),total_head=g.get("params"))
        for s in SPLITS:
            v = data[s][m]
            r[s+"_pct"] = round(100*v["accuracy"],4)
            r[s+"_seed_hits"] = " / ".join(str(round(x["n"]*x["accuracy"])) for x in by_seed[s][m].values())
        for metric in ("strict_accuracy","cw_rate","wc_rate","shuffle_consistency","shuffle_rank",
                       "delete_accuracy","delete_consistency","delete_common_consistency","delete_rank",
                       "delete_cw_rate","delete_wc_rate"):
            x = data["test"][m][metric]
            r["test_"+metric+"_pct"] = None if x is None else round(100*x,4)
        for baseline in ("native","tree","loop","loop1","legacy2"):
            for field in ("delta_pp","low_pp","high_pp"):
                pair = pairs["test"].get((m,baseline))
                r["vs_"+baseline+"_"+field] = round(float(pair[field]),4) if pair else 0.
        r["test_round_pct"] = " / ".join(f"{100*x:.2f}" for x in data["test"][m]["round_accuracy"])
        for key in ("mean_flops","p50_ms","p95_ms","peak_mib"):
            r["dev_panel_"+key] = g.get(key)
        r["cpu_p50_ms"] = cpu.get(m,{}).get("p50_ms")
        results.append(r)
    write_csv(dest/"matrix.csv",results)
    figure(dest/"paired.png",pairs)
    with (dest/"audit.json").open("x",encoding="utf8") as f:
        json.dump(verified,f,indent=2)
    print(verified)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dest",type=Path)
    args = p.parse_args()
    main(args.out,args.dest or args.out/"summary")
