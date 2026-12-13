# How Does Pruning Change Failure Attribution in Multi-Agent Systems?

Anonymous submission

## Abstract

When a multi-agent plan fails, a diagnosis can tell us which action to inspect first. Does narrowing the list of suspects help if the correct action remains available? We hold the execution trace fixed and separate the effect of restricting the choice from that of rescoring the remaining actions. On 134 Who&When traces, KEV-4B initially identifies the annotated step in 26 cases. In eight of these, removing just one other option can overturn the correct diagnosis. We also observe rank reversals in the underlying language model. We adapt tree attention to KEV so it reads each option separately before comparing them. Across 489 shortlists from four filters, this reduces switches due to rescoring from 89 to 3. Losses of correct answers fall from 12 to 1, but corrections also fall from 17 to 0. Evaluating a filter requires tracking both outcomes.

## 1 Introduction

A geometry agent calls a tool to read a diagram. The terminal reports an error. The agent computes an area anyway and submits the wrong answer. Should we inspect the tool call, the error message, or the assumptions behind the calculation? Our choice could determine where plan repair begins.

Other agents may recover from a failed action or proceed on an unchecked assumption. The first visible error and the action most worth revisiting can be several steps apart. Failure attribution asks us to identify the critical step from the task and its execution trace.

In Figure 1, a Who&When task (Zhang et al. 2025) asks for the area of a polygon given lengths marked on a diagram. A handoff suggests a regular hexagon with side length 10. At step 4 the geometry agent tries to read the diagram. At step 5 the terminal reports that the tool is missing. At step 7 the agent uses the suggested dimensions to obtain 259.81. The arithmetic is sound given that assumption. Yet the tool never returned a length, and nobody verified the shape. The reference answer is 39. The dataset marks step 7 as the critical error.

![Figure 1 Three choices on geometry trace AG-0048](figures/01_geometry.png)

**Figure 1** Three choices on geometry trace AG-0048. The top panel summarizes four steps. Columns below retain the original step numbers. Both $B$ and $C$ allow steps 1, 4, and 7. Rescoring moves step 4 ahead of the annotated step 7.

Given all ten steps, the attribution model picks step 7. If we first identify the agent most likely to be responsible and keep only its actions, steps 1, 4, and 7 remain. We have the right agent, and the model can still read the error at step 5 in the trace. Asked to choose again, it picks step 4.

What overturned a correct diagnosis? We insert a comparison that costs no extra model call. We save all ten scores, pick the highest-scoring survivor, then ask the model to score the survivors again. On the original scores, step 7 leads step 4 by 0.098. After rescoring, it trails by 0.259. The two steps have traded places.

We call this restriction of the available choices candidate pruning. Had step 7 been excluded, we would know to revisit the filter. Here, rescoring redirected the investigation from an unchecked assumption to a tool call. The final answer alone gives little indication of which part of the diagnosis went wrong.

We start with actual filters and narrow the intervention to a single option. We then test other models, coding traces, and ordinary multiple-choice questions. Finally, we ask whether changing how the model reads options helps preserve correct diagnoses.

## 2 From Execution Diagnosis to Choice

Once a plan fails, diagnosis asks what went wrong. Repair also requires deciding which actions to keep and which to repeat. Work on multi-agent plan execution distinguishes primary faults from their downstream effects (de Jonge, Roos, and Witteveen 2009). In hierarchical task networks, constraints on executed actions affect which repairs are available (Zaidins et al. 2025). We study the choice just before repair. If a system passes only a few actions on for inspection, will the diagnosis still point to the same critical step? We measure agreement with an annotation. We do not rerun repaired plans.

Who&When separates who made the mistake from when it occurred. Its Hybrid method first selects an agent and then inspects that agent's actions (Zhang et al. 2025). Other methods use temporal or causal links. MASPrism traces signs of failure back to suspect steps, whereas TRIAGE prioritizes repair sites under a budget (Liu et al. 2026c; Wang 2026). DeFA follows dependencies between actions (Deng et al. 2026). To compare the consequences of these different ways of directing attention, we hold the final attribution model fixed.

Even when two options stay the same, their relative appeal can depend on the alternatives around them. Choice research calls this a context effect (Seshadri, Peysakhovich, and Ugander 2019). In machine decisions, adding a third option can change the margin between the correct answer and a competitor (Rajput, Chauhan, and Kosaraju 2026). A smaller margin can leave the winner unchanged. For failure attribution, we need to know whether two steps actually trade places and which action ends up first.

Tree and block attention limit what each option can read about other options to reduce sensitivity to order (Liu et al. 2026a; Amit 2026). Reversing a list still gives the final comparison access to every option. Deleting an option also changes what is available at that comparison. Whether a model robust to reordering can preserve a correct diagnosis after pruning remains an open empirical question.

## 3 Separating Restriction from Rescoring

### 3.1 Holding the Trace Fixed

Of the 184 original Who&When traces, 134 fit in full within our 8,192-token budget. They represent 124 task groups because some tasks have multiple runs. Automatically generated systems account for 120 traces and hand-crafted systems for 14. Each trace has one annotated step among 4 to 20 possible choices.

We checked all 1,229 public messages. The model sees the task, the attribution instructions, and the messages in chronological order. An initial human request stays in the trace but is ineligible for attribution. We withhold external attachments, reference answers, and attribution labels. In the geometry case the model can judge the evidence for the assumption without seeing the original diagram.

Each option gives the original step number, speaker, and up to the first 12 tokens of the message. Pruning changes only eligibility. Surviving options retain their wording, numbers, and chronological order unless we explicitly reorder them. An unannotated step may still contain a local mistake or evidence about another step.

### 3.2 Two Decisions on the Same Shortlist

Let $x$ denote the trace, $S$ the original ordered list, and $T$ the nonempty list after filtering or reordering. Write $s_i(x,U)$ for the score of step $i$ given list $U$. Using the original step IDs, we define three choices

$$
\begin{aligned}
 A &= \arg\max_{i\in S} s_i(x,S),\\
 B &= \arg\max_{i\in T} s_i(x,S),\\
 C &= \arg\max_{i\in T} s_i(x,T).
\end{aligned}\tag{1}
$$

$A$ is the original choice. For $B$, we cross out excluded steps on the original score sheet and pick the highest-scoring survivor. For $C$, we show the model $T$ and score the steps again. Thus $A$ to $B$ isolates restriction and $B$ to $C$ isolates rescoring. Ties go to the first option in the order used to compute the scores.

Let $h(i)$ equal 1 if step $i$ matches the annotation and 0 otherwise. On each trace, the change in accuracy satisfies

$$
h(C)-h(A) = [h(B)-h(A)]+[h(C)-h(B)] .\tag{2}
$$

A filter can correct an error and rescoring can undo the correction, leaving no net change. At each stage, we count corrections, losses of correct answers, and switches between wrong answers separately.

If $A$ survives, $B=A$. No subsequent switch can be due to removing the original choice. A strict rank reversal occurs when two surviving steps' score difference changes sign, excluding ties. Neither step need rank first, so we distinguish reversals from changes in the final choice.

### 3.3 Models and Units of Analysis

KEV-4B (Palmer 2026b) scores all options in one pass. We ask for the earliest decisive error whose correction could avert failure. We use logits within each input, without generating text. KEV-4B, 9B, and 27B use revisions 6cfce5c2, b5d8c18e, and 01b81998, respectively. Our main 4B runs use Linux, 24 GB RTX 3090 GPUs, PyTorch 2.6.0, CUDA 12.4, Transformers 5.22.1, and PEFT 0.21.2.

With one option left, $B$ and $C$ must agree. We include these cases in overall accuracy. To study losses of initially correct choices, we require a shorter list retaining the label and at least one alternative. We count both deletions and affected questions. For paired 95% intervals, we resample task groups on Who&When and questions on coding tasks, keeping all deletions together. We take the 2.5th and 97.5th percentiles of 10,000 bootstrap replicates.

## 4 Does Narrowing the Choice Help?

### 4.1 Which Steps Survive Each Filter?

All filters operate without labels. Our Hybrid adaptation asks Qwen3-8B (Qwen Team 2025) to read the full trace and name the agent most directly responsible. We keep its actions. Binary asks which half contains the critical error, giving the first half the extra step for odd lengths. We chose round one in advance because either half of any trace leaves KEV at least two options. We ran Hybrid on December 11 and Binary on December 13, 2026, with revision b968826d, vLLM 0.8.5, greedy decoding, thinking disabled, seed 42, and a 64-token output limit.

For MASPrism, we take up to three eligible steps from archived final rankings (Liu 2026). For TRIAGE, we keep the three priority sites before repair evaluation. Qwen3-8B rates each trace five times and the filter accounts for potential downstream effects. Of 670 replies, 257 omit at least one step. We retain the original handling of missing scores. On 35 traces all five replies copy the example step numbers and scores exactly. These lists let us study downstream choices but cannot establish the original methods' repair performance.

Our simplified dependency search links actions through cues such as code and its output or repeated key content. Starting from each of KEV's three highest-ranked steps, the search moves to a higher-scoring neighbor until none exists or a step repeats. We pool the distinct endpoints of the three paths.

### 4.2 Two Ways to Get 24 Right

Binary and TRIAGE both finish with 24 correct diagnoses in Table 1, two fewer than before pruning. Binary eliminates the correct option on 14 initially correct traces and corrects nine errors by restriction alone, leaving 21 correct. Of 13 subsequent switches, three correct an error and ten merely change which wrong answer wins. The model retains all 12 initially correct diagnoses where the label survives.

| Filter and model | Label kept | $A$ Full | $B$ Restricted | $C$ Rescored | $A\!\to\!B$ | $B\!\to\!C$ | Lost / at risk |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid (4B) | 75 | 26 | 40 | 38 | 23 / 9 | 1 / 3 | 1/10 |
| Binary, round 1 (4B) | 65 | 26 | 21 | 24 | 9 / 14 | 3 / 0 | 0/12 |
| MASPrism (4B) | 81 | 26 | 35 | 37 | 25 / 16 | 2 / 0 | 0/10 |
| TRIAGE (4B) | 64 | 26 | 23 | 24 | 10 / 13 | 4 / 3 | 0/13 |
| Dependency (4B) | 52 | 26 | 25 | 29 | 1 / 2 | 10 / 6 | 6/19 |
| Hybrid (27B) | 75 | 47 | 47 | 50 | 19 / 19 | 6 / 3 | 1/19 |

**Table 1** Five filters on 134 traces. Label kept counts traces where the annotation survives. Columns $A$ through $C$ count correct answers. Arrows report corrections / losses at each stage. The final column counts losses among initially correct cases where the list shrank and retained the label and an alternative. Both Hybrid rows use the same lists.

TRIAGE reaches 23 before rescoring. Its net gain of one comprises four corrections and three losses. The last column still reads 0/13 because all three losses undo fresh corrections by the filter. Comparing only initial and final accuracy hides this sequence.

Binary search to completion takes 398 decisions by Qwen3-8B and finds the label on eight traces. With one option left, KEV has no choice. We report this endpoint separately from the first round.

### 4.3 Losses Behind an Average Gain

The two effects of Hybrid point in opposite directions in Figure 2. Restricting the list raises the number correct from 26 to 40. Rescoring corrects one error and introduces three, leaving 38 correct. The overall gain is 8.96 percentage points (95% interval $[0.75,17.16]$). Two losses undo fresh corrections. The third is the geometry case in Figure 1.

![Figure 2 Change in KEV-4B accuracy from restricting the list (circles) and rescoring it (diamonds)](figures/02_effects.png)

**Figure 2** Change in KEV-4B accuracy from restricting the list (circles) and rescoring it (diamonds). Bars show paired 95% bootstrap intervals over task groups. Values to the right of zero indicate a net gain.

The same shortlist can favor different models on different traces. On the geometry task, KEV-27B initially picks the tool error at step 5. Hybrid removes it and 27B picks step 7 with either set of scores. On landmark task AG-0081, step 6 identifies the Eiffel Tower without checking the image. Hybrid retains steps 6, 8, and 9. KEV-4B moves from step 7 to the correct step 6. KEV-27B starts at step 6 but after rescoring chooses step 9, which only instructs the system to stop.

Dependency search gains three correct diagnoses overall but loses six of the 19 initially correct cases still at risk. Of its ten corrections from rescoring, nine occur on lists identical to taking the same number of top-scoring steps directly. Matching list sizes on every trace, the direct approach gets 28 right, a single fixed random draw gets 20, and dependency search gets 29. With only one more success than the direct approach, the contribution of the graph itself is hard to establish.

## 5 What If We Change Just One Option?

Hybrid removed seven options in the geometry case. Did KEV switch because so few options remained? We restore all ten and try the smallest change.

### 5.1 Removing One Unannotated Step

We remove one unannotated option at a time, restoring it between trials. In the geometry case, removing step 1 changes the choice from step 7 to step 5. The gap drops from $+0.057$ to $-0.219$. Removing only step 5 makes step 4 win. The assumption and the tool error remain in the trace. Only their eligibility changes.

Of the 1,081 deletions in Table 2, 108 remove the original top choice. On the 26 traces KEV-4B initially gets right, the top choice always survives. Of 206 deletions on these traces, 34 cause a loss, spread across eight traces. A single trace can admit several damaging deletions.

| Intervention | Trials | Fixed | Lost | Other |
| :--- | ---: | ---: | ---: | ---: |
| Delete one, all | 1,081 | 14 | 34 | 63 |
| Initially correct | 206 | 0 | 34 | 0 |
| Reverse order | 134 | 9 | 10 | 45 |

**Table 2** KEV-4B switches from $B$ to $C$ in full-sequence runs. Each deletion counts once. Row two is a subset of row one. Reversal uses all options once per trace, so $A=B$. Other counts switches between wrong answers. We omit unchanged choices.

Averaging changes over deletions within each trace and then equally across all 134 traces, rescoring falls 0.85 percentage points below reusing scores (95% interval $[-3.06,1.18]$). Individual losses are clear, but the direction of the average effect remains uncertain.

### 5.2 Can Two Harmless Deletions Hurt Together?

How many stops lie between South Station and Windsor Gardens, excluding both endpoints? Step 13 miscounts them and step 14 accepts the answer. KEV initially picks step 13. Removing either step 4 or 7 widens its lead (Figure 3). Removing both makes step 14 win. Adding the two separate effects would predict the wrong winner.

![Figure 3 Step 13's score minus step 14's on transit trace HC-0043](figures/03_station.png)

**Figure 3** Step 13's score minus step 14's on transit trace HC-0043. Positive gaps favor the annotated step 13. Either deletion widens its lead. Together they reverse it.

We test every pair of unannotated options on the 26 initially correct traces. Of 552 pairs where both single deletions preserve the answer, only three cause a loss together (Table 3). Both affected traces are vulnerable to other single deletions. On the 18 traces that withstand every single deletion, none of 416 joint deletions causes a loss.

| Single trials | Pairs | Joint correct | Joint error |
| :--- | ---: | ---: | ---: |
| Both correct | 552 | 549 | 3 |
| One correct | 203 | 74 | 129 |
| Both wrong | 75 | 13 | 62 |
| Total | 830 | 636 | 194 |

**Table 3** All unordered pairs of unannotated options on 26 initially correct traces. The first column records the two single deletions. The last two count correct and incorrect answers when both options are removed together.

Conversely, 13 of 75 pairs that fail both single trials recover the correct answer together. Perhaps one deletion simply rules out the mistake induced by the other. Requiring both wrong answers to remain available leaves 66 pairs. Nine still recover, all on a single trace.

For each pair we subtract the mean of its two single-deletion error indicators from the joint error indicator. Averaging first within traces, then equally across traces, gives an increase of 2.74 percentage points (95% interval $[0.51,5.13]$). Weighting pairs equally gives 2.11 points ($[-2.05,6.41]$). Traces with more options contribute more pairs and hence receive more weight in the latter estimate.

### 5.3 Separating Position from Content

Deleting an option moves later options forward. Could a preference for certain positions explain the switches? We first retain every option and reverse the order. KEV changes its choice on 64 traces (Table 2). The number correct falls only from 26 to 25, concealing ten losses, nine corrections, and 45 switches between wrong answers.

Reversal changes both position and preceding content. On 42 traces, let $X$ and $Y$ be KEV-9B's top two options and $Z$ a third chosen by fixed hash order. We place $Z$ before, between, or after the pair. Within each arrangement we replace its text with an equal number of tokens. The wording, order, and positions of $X$ and $Y$ stay fixed. We use the same triples for 27B and average over both orders of the pair.

Replacing an initial $Z$ reverses 13.1% of pairs for 9B and 6.0% for 27B (Figure 4). Neither model reverses a pair with $Z$ last. We cannot infer that deleting the last option preserves the winner.

![Figure 4 Can changing $Z$ reverse the relative ranking of $X$ and $Y$? We replace $Z$ with text of equal token length at fixed positions](figures/04_context.png)

**Figure 4** Can changing $Z$ reverse the relative ranking of $X$ and $Y$? We replace $Z$ with text of equal token length at fixed positions. Arrows show reading order. Rates average strict reversals over both orders of $X$ and $Y$.

## 6 Does the Effect Generalize?

### 6.1 Returning to KEV's Base Model

KEV is trained to score options. Could that training account for the reversals? We return to Qwen3.5-4B-Base (Qwen Team 2026a), the frozen model to which KEV-4B adds low-rank adapters and a pointer head (Hu et al. 2022; Palmer 2026b). Without that head we need another way to rank the steps. We assign a letter to each step and read the base model's score for the corresponding letter.

Of 140 Who&When Pro development traces, 63 retain multiple eligible options after KEV dependency search and allow us to match the option text and order. We form all pairs of surviving steps within each trace, giving 69 pairs. Both models score the full list and the same shortlist. Each step keeps its letter across lists. To check letter preferences, we also reverse the letter assignment without moving the steps.

KEV strictly reverses 17 of the 69 pairs. The base model reverses 23 with the original letter assignment and 21 with the reversed assignment. Only four pairs reverse under both assignments. Thus pruning can reverse rankings even in the base model, although the affected pairs depend on how we elicit the answer. Both the prompt and scoring procedure change between models, so we cannot isolate the role of any one component.

Rank reversals can occur well below first place. Do final answers also change? We return to the original 134 traces and test instruction-tuned Qwen3.5 models (Qwen Team 2026b). We assign letters in step order, protect the annotation and the model's top choice, and delete the lowest-scoring remaining option. The 4B model loses seven of its 16 correct diagnoses. The 27B model loses four of its 61 correct diagnoses and corrects five errors. Even an option assigned a very low score can affect how a model judges other steps.

### 6.2 Making the Same Deletion Across Models

Different models can rank different options last. We therefore give KEV, Jeva, two Clef models, and eight-loop SanSi (Li and Wang 2026; Cloudflare 2026a; Cloudflare 2026b; Gan, Lee, and Kang 2026) the same 134 traces in three conditions. We use the original order, its reversal, and the original order minus one unannotated option chosen by fixed hash order independently of predictions. Each model uses its own template with identical traces, step IDs, excerpts, and deletions.

On 83 traces, every model can still select its original answer. Each model switches at least once on these traces (Table 4). Six of Clef-27B's 11 switches correct errors. For SanSi, 13 of 14 replace one error with another. Jeva never switches under reversal but starts with only ten correct diagnoses. A low switch count can reflect persistent mistakes.

| Model | Correct | Reverse | Delete | Outcomes |
| :--- | ---: | ---: | ---: | ---: |
| KEV-4B | 26 | 64 | 4 | 0 / 1 / 3 |
| Jeva-4B | 10 | 0 | 1 | 0 / 0 / 1 |
| Clef-Flash-9B | 11 | 41 | 3 | 0 / 0 / 3 |
| Clef-27B | 57 | 43 | 11 | 6 / 1 / 4 |
| SanSi-2.6B | 19 | 82 | 14 | 0 / 1 / 13 |

**Table 4** Original correct answers and switches after reversal use all 134 traces. Deletion counts switches on the 83 traces where all five original choices survive. Outcomes split these switches into corrections / losses / switches between wrong answers.

On HC-0054, the annotation is step 16. Removing step 14 moves KEV from step 16 to 17. Clef-Flash and SanSi start at 17 and move to 19 and 18, respectively. Jeva and Clef-27B keep their original wrong answers. The same deletion thus produces three distinct responses.

### 6.3 From Execution Traces to Multiple Choice

We next change how agents divide the work. MacNet in Who&When Pro provides 175 four-step coding traces (Liu et al. 2026b). The text-based evaluation protocol we use accepts multiple step IDs on some traces (AG2 2026). Moving between two accepted IDs counts as a switch and remains correct.

We drop the step KEV-4B scores lowest without consulting the labels. Correct diagnoses fall from 71 to 57, with eight corrections and 22 losses. Accuracy changes by $-8.0$ percentage points (95% interval $[-13.7,-2.3]$). Even on the 82 traces retaining every accepted answer, 18 of 59 initially correct diagnoses are lost. All 22 losses occur on traces accepting both steps 2 and 3, so the decline may depend on where the accepted answers occur.

In attribution, a removed step remains in the trace. In ordinary multiple choice a deleted option usually disappears altogether. We take 320 five-option questions each from the training splits of AQuA-RAT for math and CommonsenseQA for commonsense reasoning (Ling et al. 2017; Talmor et al. 2019). We select by fixed hash order after excluding previous samples and near duplicates, also removing repeated numeric templates for math. For each of three KEV sizes (Palmer 2026a; Palmer 2026b; Palmer 2026c), we delete each wrong answer in turn, starting from the full question.

In Table 5, one deletion can overturn 37 of 156 initially correct math answers at 4B, compared with ten of 248 commonsense answers. Examples persist at 27B on all three tasks. Each five-option question admits four such deletions, whereas the number varies with trace length in attribution. The sets of initially correct questions also differ across models. The ratios establish recurrence across tasks but give no direct ranking of task difficulty or model stability.

| Task | 4B | 9B | 27B |
| :--- | ---: | ---: | ---: |
| Who&When | 8/26 | 11/30 | 11/47 |
| AQuA-RAT | 37/156 | 17/171 | 23/201 |
| CommonsenseQA | 10/248 | 16/252 | 8/270 |

**Table 5** Initially correct answers that can be lost by deleting one incorrect option, out of all initially correct answers for each KEV model. Each question counts once, regardless of how many deletions cause a loss.

## 7 Can Reading Options Separately Help?

Figure 4 offers a clue to the losses we see across models and tasks. If changing earlier text reverses two later options, have their representations already changed before the decision?

### 7.1 Swapping Inputs to the Scoring Head

KEV scores option $i$ using its final token representation $h_i$ and a shared decision token representation $h_d$ computed after all options. The pointer head projects them to the same dimension $d$ with affine maps $K$ and $Q$ and takes a scaled dot product,

$$
s_i = K(h_i)^{\mathsf T}Q(h_d)/\sqrt{d}.\tag{3}
$$

For the 17 pairs KEV reversed in the base-model comparison, we save both inputs before and after pruning. Replacing only the option representations $h_i$ with their post-pruning values reproduces all 17 reversals. Replacing only $h_d$ reproduces none.

We selected pairs that reversed. For these cases the change on the option side suffices at the head. Where it first arose remains unclear. What if each option could no longer read the others?

### 7.2 Sharing the Trace, Separating the Options

The tool error at step 5 is evidence about whether step 7 was justified. A model reading option 7 should still see that evidence in the trace. We want to limit the extra influence of presenting step 5 as a competing answer.

We adapt the tree attention of Liu et al. (2026a) to the hybrid backbone of KEV. In Figure 5, each branch reads the same task, trace, and instructions followed by its own option. It cannot read sibling branches. With prefix length $P$ and option lengths $L_i$, the decision token moves from position $P+\sum_i L_i$ to $P+\max_i L_i$. Options share position indices but retain all their tokens.

![Figure 5 Two ways to read the same options with identical KEV-4B weights](figures/05_tree.png)

**Figure 5** Two ways to read the same options with identical KEV-4B weights. Each Hybrid option on the geometry trace spans 25 tokens after a shared prefix of length $P$. Sequential reading appends options in order. Tree branches start at the same position and the decision token follows the longest branch. The middle boxes show how the two layer types combine information. The backbone repeats three Gated DeltaNet layers and one full-attention layer eight times. Both layouts use the original pointer head.

The two layer types require different ways of combining branches. In full attention, the decision token attends to the prefix, all retained branches, and itself. Gated DeltaNet layers summarize earlier tokens in a state (Yang, Kautz, and Hatamizadeh 2025). At each such layer we feed the same decision input to each branch, read out results using its own convolutional and recurrent states, then average the layer outputs over branches. Residual connections and subsequent layers proceed as usual. After the last layer, Equation (3) scores each step. No retraining is required.

This blocks one path by which options affect one another. The shared decision still depends on all survivors. Removing a uniquely longest branch also moves the decision token. We therefore test both reversal and deletion and track what happens to initially wrong answers.

### 7.3 From Controlled Deletions to Actual Filters

We also test the independently trained Amit CI (Amit 2026). We use 134 traces plus 100 questions each from the AQuA-RAT development and CommonsenseQA validation splits. We remove one unannotated option by fixed ordering or take the first or last unannotated option. Sequential KEV switches on 16 of 225 attribution deletions and tree KEV on none (Table 6). Segmented scoring gives 63 sequential switches under reversal. Full-sequence scoring in Table 2 gives 64. We compare methods within each run.

| Model | Reverse | Delete | Math | CSQA |
| :--- | ---: | ---: | ---: | ---: |
| Sequential KEV | 63 | 16 | 29 | 3 |
| Tree KEV | 0 | 0 | 0 | 0 |
| Amit CI | 7 | 1 | 0 | 1 |
| Comparisons | 134 | 225 | 200 | 215 |

**Table 6** Switches under matched interventions. Reverse and Delete use Who&When. Math and CSQA use single deletions. Reversal counts traces. Deletion counts distinct question–option pairs preserving the label and all three original choices. Both KEV variants share weights.

Stability can also preserve errors. In a separate test we fix one deletion per trace that retains the label and top choice. Tree KEV keeps all 26 correct diagnoses and all 108 errors. What happens with actual filters, which can remove the original winner?

We reuse the four 4B filters other than Binary in Table 1. Each trace contributes four lists. Of 536 lists, 46 contain one option and one is unchanged. Table 7 counts switches on the remaining 489. Sequential rescoring changes 89 choices, losing 12 correct answers and correcting 17 errors. Tree rescoring changes three, losing one and correcting none.

| Filter | Eligible lists | Sequential switches | Tree switches | Sequential correct | Tree correct | Tree minus sequential and 95% interval (points) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 102 | 1 / 3 / 13 | 0 / 0 / 0 | 38 | 40 | $+1.49\;[-3.03,6.11]$ |
| MASPrism | 134 | 2 / 0 / 9 | 0 / 1 / 0 | 37 | 35 | $-1.49\;[-6.98,3.79]$ |
| TRIAGE | 134 | 4 / 3 / 15 | 0 / 0 / 1 | 24 | 29 | $+3.73\;[0.00,7.69]$ |
| Dependency | 119 | 10 / 6 / 23 | 0 / 0 / 1 | 29 | 32 | $+2.24\;[-2.19,6.67]$ |
| Total | 489 | 17 / 12 / 60 | 0 / 1 / 2 |  |  |  |

**Table 7** Each layout computes its own $A$, $B$, and $C$ with the same filters. Switches from $B$ to $C$ are corrections / losses / switches between wrong answers on strictly shorter lists with at least two options. Final counts and paired differences in percentage points use all 134 traces per filter. A trace can contribute to several lists.

With dependency search, tree KEV gets 32 right, three more than sequential KEV. It already has 32 at $B$. Rescoring merely changes one wrong answer to another. Both layouts get 26 right on full lists, with just 17 in common. In Figure 1, tree KEV starts at step 5. Once Hybrid excludes it, both old and new scores favor step 4. Tree KEV avoids a loss because it was wrong from the start.

To compare like cases, we require both layouts to start correct and the shorter list to retain the label and an alternative. Dependency search yields 13 such traces. Sequential KEV loses two and tree KEV keeps all 13. Hybrid, MASPrism, and TRIAGE yield five, six, and 12 traces with no losses for either layout. All four intervals for final accuracy differences include zero.

### 7.4 Do the Three Switches Survive Recalculation?

The three tree switches have narrow margins. On AG-0027 the label is step 2, yet KEV picks step 3. After MASPrism filters the list, step 2 leads step 1 by 0.0049 on the old scores but trails by 0.0090 on the new ones. The sequence $3,2,1$ shows rescoring undoing a correction.

Repeating these cases with the original BF16 backbone and FP32 pointer head reproduces every score. Loading and running the same checkpoint entirely in FP32 changes $B$ but leaves $A$ and $C$ intact. The example becomes $3,1,1$. All three switches disappear and all three final answers remain wrong. Testing just these disagreements cannot establish the overall FP32 switch rate.

On an RTX 3090, mean rescoring times per list across filters range from 0.73 to 0.74 seconds for sequential KEV and 2.41 to 2.96 seconds for tree KEV. We time branch construction but exclude weight loading, tokenization, and filtering. With saved scores, $B$ requires no model call.

## 8 Discussion and Limitations

When a diagnosis directs a repair module to the wrong step, where should we intervene? On the geometry trace, MASPrism retains steps 1, 3, and 4. TRIAGE retains 4, 8, and 9. Both lead to step 4, just like Hybrid. No final scorer can recover step 7 from either of the first two lists. Hybrid keeps step 7, and reusing the scores would recover it. Three identical mistakes call for two different remedies.

We have yet to find a filter that reliably corrects errors while preserving every correct diagnosis. If the original winner survives, reusing scores protects it whether it was right or wrong. Separate reading reduces losses but also removes opportunities to correct mistakes through rescoring. Minimizing switches alone rewards consistent errors.

The token budget excludes 50 original traces, 44 from hand-crafted systems. Longer traces may have more complex dependencies. We explored multiple comparisons on the same traces. Some matched subsets contain only a few cases, and our intervals have no multiplicity adjustment. Tree reading changes option visibility, positions, and aggregation together. We cannot isolate their individual effects. Finally, identifying the annotated step does not establish that repairing it would save the task. That would require resuming execution after the repair.

## 9 Conclusion

Pruning determines which actions remain eligible and can change their ranking. Removing one unannotated option can overturn a correct diagnosis even with the full trace and the correct option intact. Keeping the best survivor under the original scores reveals which cases filtering and rescoring each help or harm. Tree KEV switches less often without a consistent accuracy gain. How can we tell, before seeing the label, when to trust the original ranking and when to reconsider it?

## References

AG2. 2026. Who&When Pro Evaluation Code. Revision 14369dcb. https://github.com/ag2ai/whowhen_pro. [Source](https://raw.githubusercontent.com/ag2ai/whowhen_pro/14369dcb079c7cdf86ed2924145d5a28ff5c73b2/whowhen_eval/score.py)

Amit, G. 2026. Permutation-Robust Decision Modeling with Candidate-Independent Block-Causal Attention. arXiv:2610.01601. [Source](https://arxiv.org/abs/2610.01601)

Cloudflare. 2026a. Clef-Flash Model Card. https://huggingface.co/Cloudflare/clef-flash.

Cloudflare. 2026b. Clef Model Card. https://huggingface.co/Cloudflare/clef.

de Jonge, F.; Roos, N.; and Witteveen, C. 2009. Primary and Secondary Diagnosis of Multi-Agent Plan Execution. Autonomous Agents and Multi-Agent Systems, 18(2): 267–294. [Source](https://link.springer.com/article/10.1007/s10458-008-9045-x)

Deng, B.; Zheng, X.; Wei, Y.; Zhou, K.; Tao, C.; Liang, R.; Chen, X.; Guo, L.; and Zhang, C. 2026. DeFA: Dependency-Guided Failure Attribution for LLM Agents. arXiv:2610.01256. [Source](https://arxiv.org/abs/2610.01256)

Gan, S.; Lee, Y.-J.; and Kang, D. 2026. SanSi: A Looped Typed Decision Model for System 1.5 Thinking. arXiv:2610.07730. [Source](https://arxiv.org/abs/2610.07730)

Hu, E. J.; Shen, Y.; Wallis, P.; Allen-Zhu, Z.; Li, Y.; Wang, S.; Wang, L.; and Chen, W. 2022. LoRA: Low-Rank Adaptation of Large Language Models. In International Conference on Learning Representations. [Source](https://openreview.net/forum?id=nZeVKeeFYf9)

Li, Q.; and Wang, X. 2026. Jeva: System One Models from First Principles. arXiv:2610.18773. [Source](https://arxiv.org/abs/2610.18773)

Ling, W.; Yogatama, D.; Dyer, C.; and Blunsom, P. 2017. Program Induction by Rationale Generation: Learning to Solve and Explain Algebraic Word Problems. In Proceedings of ACL 2017, Volume 1: Long Papers, 158–167. Association for Computational Linguistics. [Source](https://aclanthology.org/P17-1015/)

Liu, B.; Go, D.; Zalouk, S.; and Weinberger, K. Q. 2026a. Reducing Order Sensitivity in Decision Models. arXiv:2611.31174. [Source](https://arxiv.org/abs/2611.31174)

Liu, J.; Xi, H.; Zhang, S.; Zeng, Y.; Yue, T.; Wang, C.; Kang, J.; Wu, Q.; and Wang, H. 2026b. Who&When Pro: Can LLMs Really Attribute Failures in AI Agents? arXiv:2607.09996. [Source](https://arxiv.org/abs/2607.09996)

Liu, Y. 2026. MASPrism ASE 2026 Artifact. Zenodo, v1.0.0. https://doi.org/10.5281/zenodo.19940111. [Source](https://zenodo.org/records/19940111)

Liu, Y.; Feng, H.; Pu, J.; and Chen, Z. 2026c. MASPrism: Lightweight Failure Attribution for Multi-Agent Systems Using Prefill-Stage Signals. arXiv:2605.07509. [Source](https://arxiv.org/abs/2605.07509)

Palmer, J. 2026a. Kev-27B Model Card. Version 1, revision 01b81998. https://huggingface.co/jaredpalmer/kev-27b. [Source](https://huggingface.co/jaredpalmer/kev-27b/tree/01b81998019be550f0ae858727df49bac9511195)

Palmer, J. 2026b. Kev-4B: A Calibrated Decision Model on Qwen3.5-4B. https://huggingface.co/jaredpalmer/kev-4b.

Palmer, J. 2026c. Kev-9B: A Calibrated Decision Model on Qwen3.5-9B. Version 2. https://huggingface.co/jaredpalmer/kev-9b.

Qwen Team. 2025. Qwen3 Technical Report. arXiv:2505.09388. [Source](https://arxiv.org/abs/2505.09388)

Qwen Team. 2026a. Qwen3.5-4B-Base Model Card. https://huggingface.co/Qwen/Qwen3.5-4B-Base.

Qwen Team. 2026b. Qwen3.5: Towards Native Multimodal Agents. https://qwen.ai/blog?id=qwen3.5.

Rajput, D.; Chauhan, N.; and Kosaraju, S. 2026. Does a Hosted Decision Model Respect Irrelevant Alternatives? A Pre-Registered Test of Option-Set Dependence in Jev. arXiv:2610.16655. [Source](https://arxiv.org/abs/2610.16655)

Seshadri, A.; Peysakhovich, A.; and Ugander, J. 2019. Discovering Context Effects from Raw Choice Data. In Proceedings of the 36th International Conference on Machine Learning, volume 97, 5660–5669. PMLR. [Source](https://proceedings.mlr.press/v97/seshadri19a.html)

Talmor, A.; Herzig, J.; Lourie, N.; and Berant, J. 2019. CommonsenseQA: A Question Answering Challenge Targeting Commonsense Knowledge. In Proceedings of NAACL-HLT 2019, Volume 1: Long and Short Papers, 4149–4158. Association for Computational Linguistics. [Source](https://aclanthology.org/N19-1421/)

Wang, X. 2026. TRIAGE: Severity-Ranked Multi-Agent Failure Attribution. In Proceedings of IJCNLP-AACL 2026, Volume 2: Short Papers, 376–397. Association for Computational Linguistics. [Source](https://aclanthology.org/2026.aacl-short.27/)

Yang, S.; Kautz, J.; and Hatamizadeh, A. 2025. Gated Delta Networks: Improving Mamba2 with Delta Rule. In International Conference on Learning Representations. [Source](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html)

Zaidins, P.; Goldman, R. P.; Kuter, U.; Nau, D.; and Roberts, M. 2025. HTN Plan Repair Algorithms Compared: Strengths and Weaknesses of Different Methods. In Proceedings of the 35th International Conference on Automated Planning and Scheduling, 297–305. AAAI Press. [Source](https://ojs.aaai.org/index.php/ICAPS/article/view/36131)

Zhang, S.; Yin, M.; Zhang, J.; Liu, J.; Han, Z.; Zhang, J.; Li, B.; Wang, C.; Wang, H.; Chen, Y.; and Wu, Q. 2025. Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems. In Proceedings of the 42nd International Conference on Machine Learning, volume 267, 76583–76599. PMLR. [Source](https://proceedings.mlr.press/v267/zhang25cq.html)
