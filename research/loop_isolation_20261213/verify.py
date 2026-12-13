"""Standalone audit of local report inputs, checkpoints, links, and principal comparisons."""
import csv,hashlib,json,re
from pathlib import Path
H=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_bytes())
def csv_rows(p):
    with p.open(encoding="utf-8-sig") as f: return list(csv.DictReader(f))
def main():
    for name in ("实验结果.md","复现.md","补充表.md","相关结构.md","von/README.md","sansi/结果.md"):
        path=H/name
        for url in re.findall(r"\]\(([^)]+)\)",path.read_text(encoding="utf-8")):
            if not url.startswith("http"):
                assert (path.parent/url.partition("#")[0]).exists(),(name,url)
    n=0
    for folder in ("learned","timeline","routing"):
        here=H/folder
        a=load(here/"manifest.json")
        assert sha(here/"predictions.jsonl")==a["predictions_sha256"]
        for script,digest in a.get("scripts",a.get("sha256",{})).items():
            assert sha(H/script)==digest,script
        for m,row in a["models"].items():
            assert len(row["epochs"])==10 and sha(here/"weights"/(m+".pt"))==row["sha256"]
            assert sha(here/"config.json")==row["config"]
            n+=1
    assert n==42
    for p in (H/"frozen").glob("eval/*/audit.json"):
        a=load(p)
        assert all(v["stage"]=="sealed" for v in a["parts"].values())
        for k in ("cases","contrasts","summary"):
            assert sha(p.parent/(k+".csv"))==a[k+"_sha256"]
    data=csv_rows(H/"routing/competition.csv")
    for m,arm,expected in [
        ("pointer","short",(1608,4320,13,6,1457,399)),("isolated","short",(1608,4320,0,0,0,390)),
        ("tree","short",(536,1440,1,1,484,136)),("pointer","drop_one",(1635,20118,12,2,1626,None)),
        ("isolated","drop_one",(1635,20118,0,0,0,None)),("tree","drop_one",(545,6706,4,1,527,None))]:
        rows=[r for r in data if r["method"]==m and (r["arm"]==arm or (arm=="short" and r["arm"] in
                 ("dependency","masprism_top3","triage","hybrid")))]
        actual=(len(rows),*[sum(int(r[k]) for r in rows) for k in ("pairs","flips","switch")],
                sum(float(r["max_gap"])>.001 for r in rows),
                sum(int(r["C_hit"]) for r in rows) if arm=="short" else None)
        assert actual==expected,(m,arm,actual)
    tables=csv_rows(H/"routing/summary.csv")
    for s,expected in [("ww",[78,78,95,94,32]),("test",[198,183,348,347,362]),
                       ("framework_holdout",[279,300,525,540,566]),("extra",[3,3,3,3,4])]:
        panel={r["method"]:sum(int(r["seed"+str(j)]) for j in (41,42,43)) for r in tables
             if r["split"]==s and r["target"]=="gold" and r["scope"]=="all" and r["arm"]=="full"}
        assert [panel[k] for k in ("native","tree","pointer","isolated","ind3")]==expected,s
    print("Verified report links, 42 checkpoints, sealed partitions, full-menu scores and re-score counts.")
if __name__=="__main__": main()
