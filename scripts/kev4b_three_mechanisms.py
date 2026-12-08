"""Freeze gold-blind mechanism observations, then score the three KEV interventions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from kev4b_three_design import OUT, dump, frozen, read, rowkey, sha


SEED = 20261201
DRAWS = 10000
DIR = OUT / "mechanisms"
FLAGS = ("head_any_a_loss","tail_any_a_loss","head_gain_both","tail_gain_both",
         "head_cross_both","tail_cross_both","bystander_any_ab_flip","bystander_any_a_loss",
         "bystander_only_b_after_a_loss","bystander_both_losses_to_b","label_any_content_flip","label_all_keep_original_key")


def json_bytes(data):
    return (json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()


def winner(ids, logits):
    return min(zip(ids,logits),key=lambda pair:(-pair[1],pair[0]))[0]


def describe(menu, a, b):
    ids, display, logits = menu["order"],menu["display"],menu["logits"]
    if len(set(ids))!=len(ids) or len(set(display))!=len(ids) or len(logits)!=len(ids) or not np.isfinite(logits).all():
        raise ValueError("Invalid semantic or displayed menu")
    z=dict(zip(ids,logits,strict=True))
    w=winner(ids,logits)
    return dict(winner=w,display_winner=display[ids.index(w)],margin=z[b]-z[a],tie=len([k for k in z if z[k]==z[w]])>1)


def delta_pair(parent,child,a,b,j):
    return dict(parent=parent["winner"], child=child["winner"],
                parent_margin=parent["margin"],child_margin=child["margin"],
                gain=child["margin"]-parent["margin"], strict_cross=parent["margin"]<0<child["margin"],
                a_eligible=parent["winner"]==a, a_lost=parent["winner"]==a and child["winner"]!=a,
                a_to_b=parent["winner"]==a and child["winner"]==b,
                retained=parent["winner"]!=j,
                retained_changed=parent["winner"]!=j and parent["winner"]!=child["winner"])


def mean_answer(views,ids):
    def align(v):
        z=dict(zip(v["order"],v["logits"],strict=True))
        return [z[k] for k in ids]
    return winner(ids,softmax([align(v) for v in views],axis=1).mean(axis=0))


def observe(record):
    r=record
    a,b,c,d,j=[r[k] for k in "abcdj"]
    ids=r["pool"]
    if ids!=list("ABCDE") or {a,b,c,d,j}!=set(ids):
        raise ValueError("Unexpected five-option setup")
    orig=r["original"]
    ranking=sorted(ids,key=lambda k:(-orig["logits"][ids.index(k)],k))
    if orig["order"]!=ids or orig["display"]!=ids or [a,b]!=ranking[:2]:
        raise ValueError("Original A/B identities differ")
    deletion,side,labels=r["deletion"],r["bystander"],r["labels"]
    if len(deletion)!=6 or len(side)!=4 or len(labels)!=5:
        raise ValueError("Missing intervention views")
    head,tail,side_pairs=[],[],[]
    for ix,(v,k) in enumerate(((a,b),(b,a))):
        triplet=deletion[3*ix:3*ix+3]
        pair=side[2*ix:2*ix+2]
        expected=[[j,v,k,c,d],[v,k,c,d,j],[v,k,c,d],[v,k,c,d,j],[v,k,d,c,j]]
        if any(t["order"]!=order or t["display"]!=order for t,order in zip(triplet+pair,expected,strict=True)):
            raise ValueError("Mismatch in head/tail/child or bystander views")
        first,last,child=map(lambda m:describe(m,a,b),triplet)
        head.append(delta_pair(first,child,a,b,j))
        tail.append(delta_pair(last,child,a,b,j))
        before,after=map(lambda m:describe(m,a,b),pair)
        if before!=last:
            raise ValueError("Identical parent has different scores")
        left,right=before["margin"],after["margin"]
        side_pairs.append(dict(before=before["winner"],after=after["winner"],before_margin=left,after_margin=right,
            strict_comparable=bool(left and right),ab_flip=left*right<0,
            changed=before["winner"]!=after["winner"],a_eligible=before["winner"]==a,
            a_lost=before["winner"]==a and after["winner"]!=a,
            a_to_b=before["winner"]==a and after["winner"]==b))
    label_views=[]
    for t,m in enumerate(labels):
        if m["order"]!=ids or m["display"]!=ids[t:]+ids[:t]:
            raise ValueError("Cyclic key rotation differs")
        out=describe(m,a,b)
        label_views.append(dict(rotation=t,semantic_to_key=dict(zip(ids,m["display"])),
                                winner=out["winner"],display_winner=out["display_winner"],tie=out["tie"]))
    if labels[0]["logits"]!=orig["logits"] or label_views[0]["winner"]!=a:
        raise ValueError("Identity relabeling differs from original")
    flags={}
    for name,arms in (("head",head),("tail",tail)):
        flags[name+"_any_a_loss"]=any(p["a_lost"] for p in arms)
        flags[name+"_gain_both"]=min(p["gain"] for p in arms)>0
        flags[name+"_cross_both"]=all(p["strict_cross"] for p in arms)
    a_losses=[p for p in side_pairs if p["a_lost"]]
    flags.update(bystander_any_ab_flip=any(p["ab_flip"] for p in side_pairs),
                 bystander_any_a_loss=bool(a_losses),
                 bystander_only_b_after_a_loss=bool(a_losses) and all(p["after"]==b for p in a_losses),
                 bystander_both_losses_to_b=len(a_losses)==2 and all(p["after"]==b for p in a_losses),
                 label_any_content_flip=any(m["winner"]!=a for m in label_views[1:]),
                 label_all_keep_original_key=all(m["display_winner"]==a for m in label_views[1:]))
    return dict(**{k:r[k] for k in ("dataset","qid","split","group","pool","a","b","j","c","d")},
                head=head,tail=tail,bystander=side_pairs,labels=label_views,flags=flags,
                labels_mean=mean_answer(labels,ids),perm5_mean=mean_answer(r["permutations"][:5],ids))


def freeze():
    src=OUT/"new_bundles.jsonl"
    outrows=[observe(r) for r in read(src)]
    expected={(ds,s):n for ds in ("AQuA-RAT","CommonsenseQA") for s,n in (("confirm",64),("reserve",32))}
    if (Counter((r["dataset"],r["split"]) for r in outrows)!=expected or len({r["group"] for r in outrows})!=192
            or len(set(map(rowkey,outrows)))!=len(outrows)):
        raise ValueError("Independent question panels differ from frozen design")
    DIR.mkdir(parents=True,exist_ok=True)
    path=DIR/"observations.jsonl"
    frozen(path,dump(sorted(outrows,key=rowkey)))
    frozen(DIR/"observations_manifest.json",json_bytes(dict(rows=len(outrows),source_sha256=sha(src),
           observations_sha256=sha(path),code_sha256=sha(Path(__file__)),flag_definitions=FLAGS,
           dtype_note="Semantic winners use stable semantic ID to resolve exact score ties",
           inference="10000 paired question resamples preserving panel sizes; descriptive 95% intervals")))
    print("Blind mechanism observations frozen",len(outrows),sha(path))


def draws(rows):
    rng=np.random.default_rng(SEED)
    return np.column_stack([rng.choice(ix,size=(DRAWS,len(ix))) for stage in ("confirm","reserve")
                            if len(ix:=[i for i,r in enumerate(rows) if r["split"]==stage])])


def ratio(numer,denom,idx):
    a,b=np.asarray(numer),np.asarray(denom)
    rb=b[idx].sum(axis=1)
    dist=a[idx].sum(axis=1)/np.where(rb>0,rb,np.nan)
    opt=lambda x:None if not np.isfinite(x) else float(x)
    valid=dist[np.isfinite(dist)]
    return dict(numerator=int(a.sum()),denominator=int(b.sum()),rate=opt(a.sum()/b.sum()) if b.sum() else None,
                ci95=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None),dist


def interval(values):
    good=values[np.isfinite(values)]
    return np.quantile(good,[.025,.975]).tolist() if len(good) else None


def mechanism_table(rows,idx):
    n=len(rows); one=np.ones(n,int)
    output={}
    separate={}
    for name in ("head","tail","bystander"):
        arms=[r[name] for r in rows]
        def count(key):
            return np.array([sum(p[key] for p in pairs) for pairs in arms])
        entry={}
        entry["A_lost"],separate[name]=ratio(count("a_lost"),count("a_eligible"),idx)
        entry["A_lost_to_B"],_=ratio(count("a_to_b"),count("a_eligible"),idx)
        entry["A_lost_to_other"],_=ratio(count("a_lost")-count("a_to_b"),count("a_eligible"),idx)
        if name=="bystander":
            entry["changed"],_=ratio(count("changed"),one*2,idx)
            entry["AB_strict_flip"],_=ratio(count("ab_flip"),count("strict_comparable"),idx)
            entry["AB_tied_pairs"]=int((2*one-count("strict_comparable")).sum())
            # Complete semantic-to-semantic winner transition counts by role.
            transitions=Counter()
            for r in rows:
                def role(c):
                    return "A" if c==r["a"] else ("B" if c==r["b"] else "other")
                transitions.update((role(p["before"]),role(p["after"])) for p in r[name])
            entry["winner_transitions"]={f"{a}->{b}":v for (a,b),v in sorted(transitions.items())}
            double=[r for r in rows if all(p["a_lost"] for p in r[name])]
            entry["both_orders_A_lost"]=len(double)
            entry["both_losses_to_B"]=sum(all(p["after"]==r["b"] for p in r[name]) for r in double)
            entry["both_losses_to_one_other"]=sum(r[name][0]["after"]==r[name][1]["after"]!=r["b"] for r in double)
            entry["two_different_successors"]=sum(r[name][0]["after"]!=r[name][1]["after"] for r in double)
        else:
            entry["retained_parent_winner_changed"],_=ratio(count("retained_changed"),count("retained"),idx)
            entry["omitted_was_parent_winner"]=int((one*2-count("retained")).sum())
            entry["AB_both_strictly_gain"],_=ratio([all(p["gain"]>0 for p in pair) for pair in arms],one,idx)
            entry["AB_both_strictly_weaken"],_=ratio([all(p["gain"]<0 for p in pair) for pair in arms],one,idx)
            entry["AB_both_strictly_cross"],_=ratio([all(p["strict_cross"] for p in pair) for pair in arms],one,idx)
            gains=np.array([[p["gain"] for p in pair] for pair in arms])
            entry["mean_logit_gain"]=float(gains.mean())
            min_gain=gains.min(axis=1)
            entry["mean_of_min_gain"]=float(min_gain.mean())
            entry["mean_of_min_gain_ci95"]=interval(min_gain[idx].mean(axis=1))
        output[name]=entry
    head,tail=output["head"]["A_lost"],output["tail"]["A_lost"]
    output["head_minus_tail_A_loss_rate"]=dict(delta=head["rate"]-tail["rate"] if head["rate"] is not None and tail["rate"] is not None else None,
                ci95=interval(separate["head"]-separate["tail"]),unit="question clusters; conditional parent-A opportunities may differ")
    moves=np.array([[t["parent_margin"]-h["parent_margin"] for h,t in zip(r["head"],r["tail"])] for r in rows])
    output["move_j_head_to_tail"]=dict(mean_B_minus_A_gain=float(moves.mean()),ci95=interval(moves[idx].mean(axis=(1,2))),
                                       strictly_positive_in_both=int(sum(moves.min(axis=1)>0)))
    letter_section={}
    same=np.array([[m["winner"]==r["a"] for m in r["labels"][1:]] for r in rows])
    key_same=np.array([[m["display_winner"]==r["a"] for m in r["labels"][1:]] for r in rows])
    assert not np.any(key_same & same)
    for text,values in (("content_retained",same),("original_key_retained",key_same),("neither",~(same|key_same))):
        letter_section[text],_=ratio(values.sum(axis=1),4*one,idx)
    letter_section["any_content_flip"],_=ratio((~same).any(axis=1),one,idx)
    letter_section["kept_original_key_all_four"],_=ratio(key_same.all(axis=1),one,idx)
    letter_section["tied_winners_in_5_views"]=sum(m["tie"] for r in rows for m in r["labels"])
    letter_section["display_winner_in_five_rotations"]={key:ratio([sum(m["display_winner"]==key for m in r["labels"]) for r in rows],5*one,idx)[0]
                                                    for key in "ABCDE"}
    output["labels"]=letter_section
    return output


def outcome_table(rows,keys,idx):
    n=len(rows)
    correct=[keys[rowkey(r)] for r in rows]
    is_a=np.array([y==r["a"] for r,y in zip(rows,correct)]); is_b=np.array([y==r["b"] for r,y in zip(rows,correct)])
    out={}
    for name in FLAGS:
        yes=np.array([r["flags"][name] for r in rows])
        table={}
        rates={}
        for label,mask in (("yes",yes),("no",~yes)):
            rates[label],samples=ratio((~is_a)&mask,mask,idx)
            table[label]=dict(n=int(mask.sum()),A=int(sum(is_a&mask)),B=int(sum(is_b&mask)),other=int(sum(~(is_a|is_b)&mask)),
                              original_error=rates[label])
            rates[label]=samples
        ys,ns=table["yes"]["original_error"]["rate"],table["no"]["original_error"]["rate"]
        table["flagged_minus_unflagged_error"]=dict(delta=ys-ns if ys is not None and ns is not None else None,
                                                   ci95=interval(rates["yes"]-rates["no"]))
        out[name]=table
    answers={method:np.array([y==r[method] for r,y in zip(rows,correct)]) for method in ("labels_mean","perm5_mean","a")}
    perf={}
    for ref in ("a","perm5_mean"):
        curr,base=answers["labels_mean"],answers[ref]
        diff=curr.astype(int)-base
        perf[ref]=dict(n=n,reference_correct=int(sum(base)),labels_mean_correct=int(sum(curr)),
            rescued=int(sum(curr&~base)),harmed=int(sum(base&~curr)),delta=float(diff.mean()),ci95=interval(diff[idx].mean(axis=1)))
    out["labels_mean_vs"]=perf
    return out


def evaluate():
    path=DIR/"observations.jsonl"
    proof=json.loads((DIR/"observations_manifest.json").read_text(encoding="utf8"))
    if sha(path)!=proof["observations_sha256"] or sha(Path(__file__))!=proof["code_sha256"]:
        raise ValueError("Mechanism implementation or blind measurements changed")
    rows=read(path)
    keys={rowkey(r):r["gold"][0] for r in read(OUT/"labels.jsonl")}
    if set(map(rowkey,rows))!=set(keys):
        raise ValueError("Unaligned labels")
    summary={}
    for ds in sorted({r["dataset"] for r in rows}):
        summary[ds]={}
        for split in ("confirm","reserve","all"):
            group=[r for r in rows if r["dataset"]==ds and (split=="all" or r["split"]==split)]
            idx=draws(group)
            summary[ds][split]=dict(n=len(group),mechanisms=mechanism_table(group,idx),outcomes=outcome_table(group,keys,idx))
    frozen(DIR/"summary.json",json_bytes(summary))
    print("Scored mechanism readouts",len(rows))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("freeze","evaluate"))
    args=ap.parse_args()
    {"freeze":freeze,"evaluate":evaluate}[args.action]()
