"""Build disjoint text-output panels from the pinned official TraceElephant release."""
from collections import Counter, defaultdict
import hashlib
import json
import re
import unicodedata
import zipfile

from kev_menu_followup_layout import ROOT, OUT, TOKENIZERS, Tokenizer, digest, freeze, lines

RELEASE = "a78a57cdcdf74a080b1bec0f56f85228d86acbac"
ARCHIVE_SHA = "8e5df3e402abfa6666ae1b656a5d516395134163774b5da1a3abae99cb83a582"
ARCHIVE = ROOT / ".cache/menu_followup_sources/traceelephant.zip"
DS = "TraceElephant"
INSTR = ("Diagnose the failed execution from its public record. For each candidate, consider whether "
         "correcting that step and continuing execution would avert the failure. Select the earliest "
         "decisive error step, distinguishing its cause from later consequences.")


def words(s):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC",s).casefold()))


def grams(ws):
    return set(zip(ws,ws[1:],ws[2:],ws[3:]))


class Queries:
    def __init__(self):
        self.exact = set()
        self.grams = []
        self.lookup = defaultdict(list)

    def add(self, text):
        w = words(text)
        if not w or w in self.exact:
            return
        self.exact.add(w)
        g = grams(w)
        for k in g:
            self.lookup[k].append(len(self.grams))
        self.grams.append(g)

    def matches(self, text):
        w = words(text)
        if w in self.exact:
            return True
        g = grams(w)
        overlaps = Counter(i for k in g for i in self.lookup.get(k,()))
        return any(n/len(g | self.grams[i]) >= .80 or
                   (min(len(g),len(self.grams[i])) >= 5 and n/min(len(g),len(self.grams[i])) >= .85)
                   for i,n in overlaps.items())


def project_steps(steps):
    """Keep every step, its agent, and the complete emitted assistant text/tool invocation."""
    out=[]
    for row in steps:
        reply = row["output"]
        if not isinstance(reply,dict) or len(reply.get("choices") or []) != 1:
            return []
        msg = reply["choices"][0].get("message")
        if not isinstance(msg,dict):
            return []
        value = msg.get("content") or ""
        if not isinstance(value,str):
            return []
        calls = msg.get("tool_calls") or msg.get("function_call")
        if calls:
            value += "\nTool call: "+json.dumps(calls,ensure_ascii=False,separators=(",",":"))
        if not value.strip():
            return []
        out.append((int(row["step_id"]),str(row["agent_name"]),value.strip()))
    return out


def main():
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ARCHIVE_SHA:
            raise ValueError("External archive differs from pinned release")
    past = Queries()
    all_task_ids = set()
    with (ROOT/"data/processed/traces.jsonl").open(encoding="utf8") as f:
        for line in f:
            row=json.loads(line)
            past.add(row["task_query"])
    for path in (ROOT/"vendor/who_when/Who&When").rglob("*.json"):
        r=json.loads(path.read_bytes())
        past.add(r["question"])
        ident=r.get("question_ID")
        if ident:
            all_task_ids.add(str(ident).strip().lower())
    tok=Tokenizer.from_file(str(TOKENIZERS[0]/"tokenizer.json"))
    rejected=Counter()
    accepted=[]
    taken=Queries()
    groups=set()
    with zipfile.ZipFile(ARCHIVE) as arc:
        metas=[n for n in arc.namelist() if n.endswith("/trace_metadata.json")]
        for name in sorted(metas,key=lambda n:digest(("trace-candidate-"+n).encode())):
            family=name.split("/")[1]
            if family.startswith("swe-agent"):
                rejected["single-agent software traces"]+=1
                continue
            meta=json.loads(arc.read(name))
            query=meta["task_instruction"]
            task=str(meta["task_id"]).strip().lower()
            if not task or not query.strip() or task in all_task_ids or past.matches(query):
                rejected["historical task ID or matching question"]+=1
                continue
            steps=json.loads(arc.read(name.replace("trace_metadata.json","step_records.json")))
            if not 4<=len(steps)<=20:
                rejected["candidate count outside 4-20"]+=1
                continue
            msgs=project_steps(steps)
            if not msgs or [i for i,_,_ in msgs]!=list(range(1,len(steps)+1)):
                rejected["missing or unaligned public text output"]+=1
                continue
            s=str(meta["mistake_step"]).strip()
            if not s.isdecimal() or int(s) not in range(1,len(steps)+1):
                rejected["unmappable official error step"]+=1
                continue
            state="Task: "+query+"\n\nExecution transcript:\n"+"\n\n".join(f"[{i}] {a}: {msg}" for i,a,msg in msgs)
            crit=[dict(id=f"s{i:04d}",text=f"Agent {a}; {' '.join(msg.split())[:42]}") for i,a,msg in msgs]
            size = (len(tok.encode(state,add_special_tokens=False).ids)+len(tok.encode(INSTR,add_special_tokens=False).ids)+3+
                    sum(2+len(tok.encode(c["id"]+": "+c["text"],add_special_tokens=False).ids) for c in crit))
            if size>8192:
                rejected["more than 8192 tokens without truncation"]+=1
                continue
            if task in groups or taken.matches(query):
                rejected["another selected trajectory for the same task"]+=1
                continue
            groups.add(task)
            taken.add(query)
            q=dict(dataset=DS,qid=family+"/"+str(meta["run_id"]),group=DS+":"+task,
                   wave="external",source_split="official_release_text_output",evidence=state,
                   instruction=INSTR,question_id="decisive_step",candidates=crit)
            label=dict(dataset=DS,qid=q["qid"],gold=[f"s{int(s):04d}"])
            accepted.append((q,label,name))
    accepted.sort(key=lambda triplet:digest(("trace-followup-split-"+triplet[0]["group"]).encode()))
    # Deterministic roughly 40/60 split at the task level, never optimize with model outcomes.
    cut=(2*len(accepted)+2)//5
    if min(cut,len(accepted)-cut)<1:
        raise ValueError("Too few new eligible external tasks for two disjoint phases")
    splits={}
    for phase,part in [(1,accepted[:cut]),(2,accepted[cut:])]:
        dest=OUT/f"phase{phase}"
        freeze(dest/"external_questions.jsonl",lines([q for q,_,_ in part]))
        freeze(dest/"external_labels.jsonl",lines([l for _,l,_ in part]))
        splits[str(phase)] = [name for _,_,name in part]
    report=dict(dataset=DS,release=RELEASE,archive_sha256=ARCHIVE_SHA,source="https://huggingface.co/datasets/TraceElephant/TraceElephant",
                screened=len(metas),excluded=dict(rejected),eligible=len(accepted),splits=splits,
                protected_queries=len(past.exact),native_original_ids=len(all_task_ids),
                projection="All step outputs and emitted tool calls. No model input histories, standalone tool logs, images, annotator reasons or task answer are supplied.")
    freeze(OUT/"external_manifest.json",(json.dumps(report,indent=2)+"\n").encode())
    print(report["excluded"],"phase sizes",cut,len(accepted)-cut)


if __name__=="__main__":
    main()
