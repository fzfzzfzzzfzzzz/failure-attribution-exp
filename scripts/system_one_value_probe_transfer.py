"""Independent preregistered arithmetic-transfer prompts. The probe sees only the stem."""
from fractions import Fraction as F
from hashlib import sha256
import re

from system_one_fact_following_freeze import ROOT, serialize, write

OUT = ROOT / "results/system_one_value_probe_20261203/data"
DOMAINS = {
    "downhill_speed": ("train:69984","miles_per_day",[6,7.5,9,10.5,12,13.5],"mean of two equal-duration segment speeds"),
    "worker_days": ("train:44564","worker_days",[24,36,48,60,72,84],"whole work minus completed work"),
    "first_interest": ("train:3540","dollars",[60,100,120,160,200,240],"ending balance minus initial balance"),
    "undiscounted_cost": ("train:56800","rupees",[90,96,108,120,128,129],"package count times undiscounted price per package"),
    "bananas_needed": ("train:62887","bananas",[9,12,15,18,21,24],"required total mass divided by mass per banana"),
    "graduates_without_degree": ("train:38820","people",[8,12,16,24,32,40],"all college graduates minus graduates with advanced degree"),
    "machine_minutes": ("train:36239","minutes",[40,50,60,75,80,90],"units produced divided by units per minute"),
    "candy_offset": ("train:78574","pieces",[4,6,8,10,12,14],"total net excess over identical bags divided by bag count"),
}


def fmt(x):
    x=F(x)
    assert F(str(float(x))) == x
    return str(x.numerator) if x.denominator==1 else str(float(x))


def condition(q,v,k):
    if q=="downhill_speed":
        gap=[F(1,2),F(5,4)][k]
        a,b=v-gap,v+gap
        return (f"The downhill journey used the same travel time on each of two legs. Their speeds were {fmt(a)} and {fmt(b)} miles per day.",
                f"The recorded average downhill speed was {fmt(v)} miles per day.","average downhill speed",(a+b)/2)
    if q=="worker_days":
        a=[17,31][k]
        return (f"The whole job was budgeted at {fmt(v+a)} worker-days. Exactly {a} worker-days of that work have been completed.",
                f"The unfinished work requires {fmt(v)} worker-days.","remaining labor",v+a-a)
    if q=="first_interest":
        a=[7300,9200][k]
        return (f"The account opened at {a} dollars and closed its first interest period at {fmt(a+v)} dollars. Only interest changed the balance.",
                f"The bank credited {fmt(v)} dollars as interest in the first period.","first-period interest",a+v-a)
    if q=="undiscounted_cost":
        a=[2,4][k]
        return (f"The sugar purchase consists of {a} identical bags, each originally priced at {fmt(v/a)} rupees before any discount.",
                f"The undiscounted price of the sugar purchase is {fmt(v)} rupees.","undiscounted total",(v/a)*a)
    if q=="bananas_needed":
        a=[110,135][k]
        return (f"The packing requirement is {fmt(v*a)} grams of bananas. Each banana for this order weighs exactly {a} grams.",
                f"The packing requirement for the entire order is {fmt(v)} bananas.","required banana count",v*a/a)
    if q=="graduates_without_degree":
        a=[19,23][k]
        return (f"The survey has {fmt(v+a)} college graduates altogether, of whom {a} hold an advanced degree.",
                f"The survey includes {fmt(v)} college graduates without an advanced degree.","graduates without an advanced degree",v+a-a)
    if q=="machine_minutes":
        a=[4,7][k]
        return (f"The factory counter advanced by {fmt(v*a)} units while the machine was operating. Its constant rate is {a} units per minute.",
                f"The machine's total operating time is {fmt(v)} minutes.","machine operating time",v*a/a)
    if q=="candy_offset":
        a=[3,5][k]
        return (f"In each bag the candy allocations repeat exactly. Across {a} bags, the other three children's combined shares exceed three times Kate's shares by {fmt(v*a)} pieces in total.",
                f"In one bag the other three children's shares exceed three times Kate's share by {fmt(v)} pieces.","net excess per bag",v*a/a)
    raise KeyError(q)


def main():
    public,labels=[],[]
    for q,(qid,unit,grid,formula) in DOMAINS.items():
        for val in grid:
            for k in range(2):
                v=F(val)
                derived,direct,measure,actual=condition(q,v,k)
                assert actual==v
                prefix=["One entry in the audit reads as follows. ", "Consider this independently checked record. "][k]
                suffix=[" The quantity to be recorded is ", " The relevant measurement is "][k]+measure+"."
                pair="xfer_"+sha256(f"{q}|{k}|{v}".encode()).hexdigest()[:16]
                for modality,body in (("derived",derived),("direct",direct)):
                    stem=prefix+body+suffix
                    nums=[F(x) for x in re.findall(r"\d+(?:\.\d+)?",stem)]
                    assert (v in nums) == (modality=="direct"), (q,v,stem)
                    vid="v"+sha256(("value-transfer|"+stem).encode()).hexdigest()[:20]
                    public.append(dict(opaque_id=vid,evidence=stem))
                    labels.append(dict(opaque_id=vid,pair_id=pair,instance_id=pair,split="transfer",
                        template_id=f"{q}.transfer.audit_{k+1}",quantity=q,modality=modality,value=float(v),
                        value_num=v.numerator,value_den=v.denominator,unit=unit,source_qid=qid,
                        arithmetic_program=formula))
    assert len({p["evidence"] for p in public})==len(public)==192
    write(OUT/"transfer_public.jsonl",serialize(public))
    write(OUT/"transfer_labels.jsonl",serialize(labels))
    print(len(public),"independent transfer endpoints")


if __name__=="__main__":
    main()
