"""Freeze template-disjoint paired stems for reading exactly verified arithmetic intermediate quantities."""
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import gcd
from pathlib import Path
import random
import re

from system_one_fact_following_freeze import digest, lines, serialize, write


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"results/system_one_fact_positions_20261203/design/pairs.jsonl"
OUT = ROOT/"results/system_one_value_probe_20261203/data"
SCHEMAS = {
    "downhill_speed": ("69984","miles_per_day", [6,"7.5",9,"10.5",12,"13.5"]),
    "worker_days": ("44564","worker_days", [24,36,48,60,72,84]),
    "first_interest": ("3540","dollars", [60,100,120,160,200,240]),
    "undiscounted_cost": ("56800","rupees", [90,96,108,120,128,129]),
    "bananas_needed": ("62887","bananas", [9,12,15,18,21,24]),
    "graduates_without_degree": ("38820","people", [8,12,16,24,32,40]),
    "machine_minutes": ("36239","minutes", [40,50,60,75,80,90]),
    "candy_offset": ("78574","pieces", [4,6,8,10,12,14]),
}
# Each tuple is the direct statement, derived premises, and common request.
# No answer choices or downstream numeric answers are embedded.
TEMPLATES = {
 "downhill_speed": [
  ("The downhill hiking rate is {v} miles per day.", "Uphill, the hikers cover {a} miles in {b} days. On the descent their daily distance is one and a half times their uphill daily distance.", "How many miles per day do they cover downhill?"),
  ("Trip record: miles covered per downhill day = {v}.", "Trip record: uphill distance = {a} miles; uphill time = {b} days. The downhill pace is 50 percent faster.", "Give the daily downhill mileage."),
  ("On this descent, a walking day covers {v} miles.", "A day descending takes the walkers half as far again as a day ascending. Their climb lasted {b} days and measured {a} miles.", "Find the rate of descent in miles per day."),
  ("The trail log lists the descent pace as {v} miles each day.", "The ascent lasted {b} days. Its route length was {a} miles. For every two miles per day of climbing speed the group manages three miles per day going down.", "What downhill speed belongs in the trail log, in miles per day?")],
 "worker_days": [
  ("The unfinished half requires {v} worker-days.", "The completed half used {a} workers for {b} days plus {c} worker-days from relief crews. The other half needs the same amount of labor.", "How many worker-days does the unfinished half require?"),
  ("The crew's estimate for the remaining half is {v} worker-days.", "First-half labor record: {b} days with {a} regular workers, plus {c} worker-days of backup. Both halves take equal labor.", "Give the labor still needed in worker-days."),
  ("For the next section the labor requirement totals {v} worker-days.", "Two sections have matching labor demands. In the section already finished, temporary staff supplied {c} worker-days in addition to a team of {a} working for {b} days.", "Determine the requirement of the next section in worker-days."),
  ("There are {v} worker-days of work in the outstanding portion.", "The outstanding portion mirrors the completed portion. Completing that portion called for {c} worker-days of help on top of {b} days worked by {a} people.", "Express the outstanding labor in worker-days.")],
 "first_interest": [
  ("The interest credited in the first period is ${v}.", "A deposit of ${a} earns simple interest at {b} percent per year for an initial period of {c} months.", "What is the interest credited for the first period, in dollars?"),
  ("Account record: the opening period's interest credit is {v} dollars.", "Account record: principal {a} dollars, annual simple rate {b} percent, opening period {c} months.", "Give the opening period's interest in dollars."),
  ("At the first credit date, the bank posts {v} dollars of interest.", "Until the first credit date, {c} months elapse with a fixed balance of {a} dollars. The yearly simple rate is {b} percent, prorated by time.", "How much interest, in dollars, is due at that first date?"),
  ("Interest alone for the initial interval comes to {v} dollars.", "For the initial {c} months the annual return is {b} percent of a deposit worth ${a}. No interest is compounded during this interval.", "Find the dollar interest for that interval.")],
 "undiscounted_cost": [
  ("The sugar purchase would have cost {v} rupees at the original price.", "After a {c} percent discount, the sugar is paid for with {a} rupees cash and {b} rupees of store credit.", "How many rupees would this purchase cost before the discount?"),
  ("Original-price equivalent of the sugar purchase: {v} rupees.", "Sugar receipt: {b} rupees of credit plus {a} rupees cash settle the full bill after a markdown of {c} percent.", "Give the original-price equivalent in rupees."),
  ("At its full price, this quantity of sugar is worth {v} rupees.", "A customer splits the reduced bill into two payments. One is {a} rupees and the other is {b} rupees. The shop had taken {c} percent off its usual price.", "Determine the full price of this quantity in rupees."),
  ("Before the sale, the sugar in this basket was priced at {v} rupees.", "The marked price was cut by {c} percent. The customer then paid {b} rupees with a voucher and the remaining {a} rupees in cash.", "What was the basket's marked price in rupees?")],
 "bananas_needed": [
  ("The group's packing list calls for {v} bananas altogether.", "There are {a} people in the group. Each needs {b} bananas, and the packing list includes another {c} spare bananas.", "How many bananas does the group need?"),
  ("Banana requirement on the packing list: {v} in total.", "Packing record: {a} guests, {b} bananas for each, and {c} spare bananas for everyone together.", "Give the total banana requirement."),
  ("The entire order for the outing is {v} bananas.", "Set aside {c} bananas as a reserve for the outing. In addition, prepare a pack of {b} bananas for each of the {a} participants.", "Find the number of bananas in the entire order."),
  ("For all lunches and spares combined, the organizers require {v} bananas.", "Each lunch bag contains {b} bananas. There are {a} such bags. The organizers keep a separate supply of {c} extra bananas.", "How many bananas are required for all lunches and extras combined?")],
 "graduates_without_degree": [
  ("In this cohort {v} college graduates have no graduate degree.", "The two offices have {a} and {b} non-college graduates. Across those offices, for every {d} non-college graduates there are {c} college graduates without a graduate degree.", "How many college graduates have no graduate degree?"),
  ("The recorded headcount of college graduates without an advanced degree is {v}.", "Roster: non-college headcounts {a} and {b} at the two branches. The ratio of college graduates without an advanced degree to all non-college staff is {c} to {d}.", "Give the headcount of college graduates without an advanced degree."),
  ("A headcount at both sites gives {v} college graduates who hold no postgraduate qualification.", "Count staff without a college degree at both sites: {b} at one, {a} at the other. The number with a college degree but no postgraduate qualification is {c}/{d} of that combined count.", "Determine the combined headcount of the latter group."),
  ("Across the workforce there are {v} people whose college degree is their highest qualification.", "One office lists {a} people without a college degree; another lists {b}. For each {d} people in their combined list, {c} others have a college degree as their highest qualification.", "How many in the workforce have a college degree as their highest qualification?")],
 "machine_minutes": [
  ("The machine operates for a total of {v} minutes.", "The machine's shift lasts {a} hours and {b} extra minutes. It is idle for {c} minutes during that shift.", "How many minutes does the machine operate?"),
  ("The machine log records {v} minutes of actual operation.", "Machine log: shift length {a} hours plus {b} minutes, stoppage time {c} minutes.", "Report actual operating time in minutes."),
  ("The net run time of the equipment is {v} minutes.", "Exclude a break of {c} minutes from the equipment's scheduled time. The schedule runs for {a} whole hours followed by a further {b} minutes.", "Determine the equipment's net run time in minutes."),
  ("Counting only time in motion, the equipment runs for {v} minutes.", "The clock shows {a} hours and {b} minutes from start to finish. For {c} minutes of that interval the equipment was stopped.", "How many minutes of the interval were actually spent running?")],
 "candy_offset": [
  ("Together, the other three children receive {v} more pieces than three of Kate's shares.", "Relative to Kate's share, one child gets {a} pieces more, another gets {b} more, and the third gets {c} fewer.", "By how many pieces does their combined share exceed three times Kate's share?"),
  ("Candy record: combined excess of the others over three Kate shares = {v} pieces.", "Candy record of differences from Kate: the first child's surplus is {a}, the second child's surplus is {b}, and the third child's deficit is {c} pieces.", "Give the combined excess in pieces."),
  ("If each of the other three had first received exactly Kate's amount, their combined increase would be {v} pieces.", "Imagine first giving all three others exactly what Kate gets. Remove {c} pieces from one portion, then add {b} pieces to a second and {a} pieces to the last.", "Find their combined increase in pieces above the three starting portions."),
  ("Compared with triple Kate's allocation, the rest of the children together have {v} extra candies.", "Three children compare allocations to Kate's: one is short by {c} candies, one is ahead by {a}, and the last is ahead by {b}.", "How many extra candies do these three have in total compared with triple Kate's allocation?")],
}
NAMES = ["Alder","Birch","Cedar","Dogwood","Elm","Maple","Spruce","Ash","Magnolia","Pine","Willow","Fir","Juniper","Oak"]
TOKEN = re.compile(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?(?![A-Za-z0-9])")


def decimal(value):
    value=F(value)
    if value.denominator == 1:
        return str(value.numerator)
    txt=format(Decimal(value.numerator)/Decimal(value.denominator),"f").rstrip("0").rstrip(".")
    assert F(txt)==value
    return txt


def evaluate(family, given):
    a,b,*other=map(F,given)
    if family=="downhill_speed": return a/b*F(3,2)
    if family=="worker_days": return a*b+other[0]
    if family=="first_interest": return a*b*other[0]/1200
    if family=="undiscounted_cost": return (a+b)/(1-other[0]/100)
    if family=="bananas_needed": return a*b+other[0]
    if family=="graduates_without_degree": return (a+b)*other[0]/other[1]
    if family=="machine_minutes": return 60*a+b-other[0]
    if family=="candy_offset": return a+b-other[0]
    raise KeyError(family)


def witnesses(family,v):
    if family=="downhill_speed":
        for days in range(2,35):
            yield (v*F(2,3)*days,days)
    elif family in ("worker_days","bananas_needed"):
        max_workers,max_days=(18,12) if family=="worker_days" else (12,8)
        for a,b in product(range(1,max_workers+1),range(1,max_days+1)):
            remaining=v-a*b
            if 0<=remaining<=max_workers:yield a,b,remaining
    elif family=="first_interest":
        for rate,months in product(range(2,16),range(2,13)):
            principal=v*1200/(rate*months)
            if principal.denominator==1 and (principal,rate,months)!=(8000,5,6):yield principal,rate,months
    elif family=="undiscounted_cost":
        for rate,cash in product((5,10,15,20,25,30,35,40,45,50), range(8,76,2)):
            credit=v*(1-F(rate,100))-cash
            if 3<=credit<=80:yield cash,credit,rate
    elif family=="graduates_without_degree":
        for num,den in product(range(1,6),range(2,8)):
            if gcd(num,den)!=1:continue
            total=v*den/num
            if total.denominator!=1:continue
            for a in range(2,int(total)-1):
                yield a,total-a,num,den
    elif family=="machine_minutes":
        for hr,partial in product((1,2),range(1,60)):
            idle=60*hr+partial-v
            if 1<=idle<=65:yield hr,partial,idle
    elif family=="candy_offset":
        for a,b in product(range(1,18),repeat=2):
            c=a+b-v
            if 1<=c<=15:yield a,b,c


def canonical(family,args):
    args=tuple(map(F,args))
    if family in ("candy_offset","graduates_without_degree"):
        return (*sorted(args[:2]),*args[2:])
    if family=="undiscounted_cost":
        return (*sorted(args[:2]),args[2])
    return args


def presented(family,tid,rep,modality,v,args):
    i=0 if modality=="direct" else 1
    evidence=TEMPLATES[family][tid][i].format(v=decimal(v), **dict(zip("abcd",map(decimal,args))))
    question=TEMPLATES[family][tid][2]
    layout=(f"File {NAMES[rep]}. {evidence} {question}",
            f"{NAMES[rep]} division. {evidence} {question}",
            f"{question} {evidence} This concerns the {NAMES[rep]} group.",
            f"At the {NAMES[rep]} site: {evidence} {question}")
    return layout[tid]


def ident(prefix,*parts):
    return prefix+sha256(json.dumps(parts,ensure_ascii=True,sort_keys=True).encode()).hexdigest()[:20]


def number_mentions(stem):
    return {F(m.group()) for m in TOKEN.finditer(stem)}


def make_controlled():
    pairs=[]
    isolated=set()
    for family,(qid,unit,grid) in SCHEMAS.items():
        vals=list(map(F,grid))
        pools={}
        for v in vals:
            allowed={}
            for raw in witnesses(family,v):
                args=tuple(map(F,raw))
                if v in args:continue
                if evaluate(family,args)!=v:raise ValueError((family,v,args))
                key=canonical(family,args)
                if key not in allowed:
                    allowed[key]=args
            pool=list(allowed.values())
            random.Random(f"value-probe-20261203/{family}/{v}").shuffle(pool)
            pools[v]=pool
        # Select across target values in rounds. Reuse individual argument values
        # across classes when possible, but never reuse a full mathematical instance.
        histories=defaultdict(set)
        seen=set()
        ranks=[(0,j) for j in range(5)]+[(1,j+5) for j in range(5)]+[(2,j+10) for j in range(2)]+[(3,j+12) for j in range(2)]
        for tid,rep in ranks:
            split="train" if tid<2 else "dev"
            for v in vals:
                usable=[a for a in pools[v] if canonical(family,a) not in seen
                        and v not in number_mentions(presented(family,tid,rep,"derived",v,a))]
                assert usable,(family,v,tid,rep,len(pools[v]))
                args=max(usable,key=lambda aa:sum(bool(histories[i,x]-{v}) for i,x in enumerate(aa)))
                key=canonical(family,args)
                seen.add(key)
                for i,x in enumerate(args):histories[i,x].add(v)
                stems={m:presented(family,tid,rep,m,v,args) for m in ("direct","derived")}
                assert v in number_mentions(stems["direct"]) and v not in number_mentions(stems["derived"])
                signature=[decimal(z) for z in key]
                instance=ident("i",family,signature)
                assert instance not in isolated
                isolated.add(instance)
                pairs.append(dict(quantity=family,split=split,value=v,unit=unit,source_qid="train:"+qid,
                                  template_id=f"{family}.{split}.style{tid}",instance_id=instance,stems=stems,
                                  arguments=list(map(decimal,args)),source_endpoint=None))
    return pairs


ANCHORS={
 "downhill_speed": [("The uphill pace is 7 miles per day. Downhill, the hikers travel one and a half times as fast.",F(7)*F(3,2)),
                    ("The uphill pace is 6 miles per day. Downhill, the hikers travel one and a half times as fast.",F(6)*F(3,2))],
 "worker_days":[("Six workers took 8 days to complete half the job. The other half needs an equal amount of labor.",6*8),
                ("Six workers took 10 days to complete half the job. The other half needs an equal amount of labor.",6*10)],
 "first_interest":[("The deposit is 8000 dollars, earning 5 percent per year with interest credited every half year. Consider the first half year.",8000*F(5,100)/2),None],
 "undiscounted_cost":[("The buyer paid 120 rupees for sugar at a discount of 6.25 percent from the original price.",120/(1-F("0.0625"))),
                      ("The buyer paid 120 rupees for sugar at the rate of 40 rupees per 43 rupees of original value.",120/F(40,43))],
 "bananas_needed":[None,("Each of nine friends needs one banana, and the group requires three extra bananas as spares.",9+3)],
 "graduates_without_degree":[("In this cohort there are 24 non-college graduates. The ratio of college graduates without a graduate degree to non-college graduates is 2 to 3.",24*F(2,3)),
                              ("In this cohort there are 24 non-college graduates. The ratio of college graduates without a graduate degree to non-college graduates is 5 to 3.",24*F(5,3))],
 "machine_minutes":[("The machine is scheduled to operate for one hour without a break.",1*60),
                    ("The machine is scheduled to operate for four thirds of an hour without a break.",F(4,3)*60)],
 "candy_offset":[("Robert gets two more pieces than Kate. Mary gets two more than Robert. Bill gets six fewer than Mary.",2+(2+2)+(2+2-6)),
                 ("Compared with Kate, the three other children get an extra two, four and six pieces respectively.",2+4+6)],
}
ANCHOR_REQUEST={
 "downhill_speed":"What is the downhill speed in miles per day?",
 "worker_days":"How much labor in worker-days does the other half require?",
 "first_interest":"How much interest, in dollars, is credited at the end of the first half year?",
 "undiscounted_cost":"How many rupees would this quantity of sugar have cost at the original price?",
 "bananas_needed":"How many bananas does the whole group require?",
 "graduates_without_degree":"How many college graduates in the cohort lack a graduate degree?",
 "machine_minutes":"For how many minutes is the machine scheduled to operate?",
 "candy_offset":"By how many pieces in total do the other three shares exceed three times Kate's amount?",
}
ANCHOR_DIRECT={
 "downhill_speed":"The calculated rate on the downhill route is {v} miles per day.",
 "worker_days":"The outstanding half of the job requires {v} worker-days.",
 "first_interest":"The first half-year credit to the savings account is ${v} of interest.",
 "undiscounted_cost":"At the old rate the sugar purchased would have cost {v} rupees.",
 "bananas_needed":"The group's total requirement for bananas is {v}.",
 "graduates_without_degree":"The cohort has {v} college graduates without a graduate degree.",
 "machine_minutes":"The scheduled operating time for this machine is {v} minutes.",
 "candy_offset":"The combined excess of the other three shares above three Kate portions is {v} pieces.",
}


def make_anchors(source):
    cases={r["qid"]:r for r in source}
    anchors=[]
    for family,(qid,unit,grid) in SCHEMAS.items():
        source_qid="train:"+qid
        source_pair=cases[source_qid]
        for index, (side,fact) in enumerate((("original",source_pair["original_fact"]),("edited",source_pair["replacement_fact"]))):
            if ANCHORS[family][index] is None:continue
            text,v=ANCHORS[family][index]
            assert F(fact)==v and v in map(F,grid)
            direct=ANCHOR_DIRECT[family].format(v=decimal(v))
            question=ANCHOR_REQUEST[family]
            stems=dict(direct=f"{direct} {question}",derived=f"{text} {question}")
            assert v not in number_mentions(stems["derived"])
            anchors.append(dict(quantity=family,split="anchor",value=F(v),unit=unit,source_qid=source_qid,
                                template_id=f"{family}.anchor.source",instance_id=ident("i",family,"source",side),
                                stems=stems,arguments=[],source_endpoint=side,source_derivation=source_pair["derivation"]))
    return anchors


def freeze():
    assert digest(SOURCE)=="2f3894c477f24d2506396a34e10c41730af0cb80aee33a23f0b3d3eef2aa2559"
    source=lines(SOURCE)
    pairs=make_controlled()+make_anchors(source)
    public,labels,ledger=[],[],[]
    seen_text=set()
    for p in pairs:
        family=p["quantity"]
        value=p["value"]
        pair_id=ident("p",family,p["instance_id"])
        shared={k:p[k] for k in ("instance_id","split","template_id","quantity","unit","source_qid","source_endpoint")}
        shared.update(pair_id=pair_id,value=float(value),value_num=value.numerator,value_den=value.denominator)
        for m,text in p["stems"].items():
            assert text not in seen_text and "A)" not in text and "choices" not in text
            seen_text.add(text)
            opaque=ident("v",text)
            public.append(dict(opaque_id=opaque,evidence=text))
            labels.append(dict(opaque_id=opaque,modality=m,**shared))
        ledger.append(dict(arguments=p["arguments"],source_derivation=p.get("source_derivation"),
                           derived_stem=p["stems"]["derived"],direct_stem=p["stems"]["direct"],**shared))
    assert len({p["instance_id"] for p in pairs})==len(pairs)
    groups=defaultdict(Counter)
    for p in ledger:
        if p["split"]!="anchor":groups[p["quantity"],p["split"],p["template_id"]][p["value"]]+=1
    assert all(len(g)==6 and set(g.values())==({5} if split=="train" else {2}) for (_,split,_),g in groups.items())
    selected={p["source_qid"]:p["quantity"] for p in ledger}
    for q in source:
        key=q["qid"]
        if key in selected: continue
        assert key in OMITTED
    random.Random(30012026).shuffle(public)
    path_files={"public.jsonl":public,"labels.jsonl":labels,"paired_ledger.jsonl":ledger,
                "source_screen.jsonl":[dict(source_qid=q["qid"],panel=q["panel"],included=q["qid"] in selected,
                                             quantity=selected.get(q["qid"]),reason=OMITTED.get(q["qid"],"A primary-panel family with multiple balanced labels and independent condition tuples.")) for q in source]}
    for name,data in path_files.items():write(OUT/name,serialize(data))
    manifest=dict(source_sha256=digest(SOURCE),script_sha256=digest(Path(__file__)),
                  endpoint_counts=dict(Counter(p["split"] for p in labels)),paired_counts=dict(Counter(p["split"] for p in ledger)),
                  grids={f:list(map(float,map(F,row[2]))) for f,row in SCHEMAS.items()},
                  sha256={k:digest(OUT/k) for k in path_files},templates="2 authored training styles x 5 instances/class, 2 independently authored held-out development styles x 2 instances/class. Direct and derived forms share template family ID; source anchors use separate wording.",
                  exclusions={"train:3540 edited":"The zero interest source endpoint is directly cued by a zero rate; zero is not a training label.",
                              "train:62887 original":"One banana per nine friends copies the target count nine from the premise."},
                  interpretations="The controlled families use new arithmetical parameterizations of existing development quantities. Source anchors retain prior numerical witnesses but rewrite text to ask for the intermediate only. They are qualitative; same source qid links the two endpoints.",
                  leakage_checks="Every derived controlled stem excludes standalone numeric mentions of its target. Every direct stem contains it. All controlled formula tuples, including commutative equivalents for applicable operands, are distinct across study splits; individual operand values may recur. Direct and derived conditions share gold and case ID. Text identity, instance IDs, and per-template balance were checked; there are no menus or downstream question labels.")
    write(OUT/"manifest.json",json.dumps(manifest,indent=2).encode())
    print(json.dumps(manifest["endpoint_counts"]),manifest["sha256"])


OMITTED={
 "train:43025":"Number of tea pairs originally depends only on one cup count. With few target classes the count directly identifies its class; this pilot prioritizes independent multi-operand cases.",
 "train:35136":"Digit-set cardinality was reserved for a future variable-length token task; fixed sets and visible set size introduce a length shortcut.",
 "train:62798":"Numerator of a reduced decimal fraction was reserved for a future structured-number representation evaluation.",
 "train:76638":"Expanded symbolic coefficient was reserved for a future formula parser; the pilot focuses on quantified narrative conditions.",
 "train:21837":"Archive-only quantity; reserved for later separate replication.",
 "train:32932":"Archive-only quantity; reserved for later separate replication.",
 "train:78799":"Archive-only quantity; reserved for later separate replication.",
}


if __name__=="__main__":
    freeze()
