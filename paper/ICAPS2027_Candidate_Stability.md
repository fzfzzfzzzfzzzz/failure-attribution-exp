# How Candidate Lists Affect Failure Attribution in Multi-Agent Executions

*Anonymous manuscript*

## Abstract

Execution monitors often narrow a set of suspect steps before selecting one for repair. We examine what happens when a filter correctly excludes a step from consideration while leaving the execution record intact. On 134 Who&When traces, KEV-4B changes its diagnosis in 21 of 315 single-deletion comparisons in which both its original choice and the annotated cause remain available. Seven correct diagnoses become incorrect, one error is corrected, and 13 errors shift to a different step. Rewriting a preceding candidate can reverse the ranking of two later candidates even when their text and positions are fixed. Encoding candidates separately or averaging scores over permutations reduces disagreement. Under one fixed deletion rule the separate-branch model also preserves all 108 initial errors. We then test whether these responses can inform answer selection. Adding the fraction of opponents a candidate defeats in both presentation orders yields 44 additional correct answers on 1,280 mathematics questions and 26 on 480 matched questions. These results establish distinct benefits for stability in failure attribution and for accuracy on the two mathematics cohorts.

## 1 Introduction

After a multi-agent execution fails, a monitor must decide where an operator should start investigating. A natural procedure is to rule out steps using dependencies or tool observations, then rank the remaining suspects against the complete execution record. A correct exclusion narrows the search. Its effect on the final diagnosis depends on whether the selector preserves its judgment about the surviving steps.

Figure 1 illustrates the issue on a Who&When-Pro trace (Liu et al. 2026b). At step 2 a coding agent deciphers a reversed instruction and gives *right* as the opposite of *left*. At step 3 the coordinator reads *left* as the past tense of *leave* and substitutes *arrived*. Given all three candidates, KEV-4B correctly attributes the error to the coordinator. A dependency search then keeps its endpoints, excluding only step 1, which specified the answer format. The record and the order of the surviving steps are unchanged. Yet the model now directs the operator to the coder, whose answer was correct.

![Three-step execution trace and reversal from step 3 to step 2 after step 1 is excluded](figures/pruning_case.png)

**Figure 1.** Failure attribution on a Who&When-Pro trace. Excluding step 1 leaves the complete execution visible and both competing steps eligible. The lines follow the surviving candidates' ranks. KEV-4B initially selects the annotated error at step 3, then selects the correct intermediate action at step 2.

A switch can send an operator away from the responsible step, as in Figure 1, or back to a cause the first decision missed. It can also transfer blame between two innocent steps without affecting accuracy. Reporting accuracy only after filtering obscures these distinctions and includes the effect of directly removing the selector's previous wrong answer. We distinguish these cases by tracking the identity and availability of the original choice on each trace.

We study direct candidate-scoring models, referred to here as *System One* models. Four questions guide the experiments. Which edits to a candidate list change the diagnosis? Can independent encoding or score aggregation make it stable across presentations? When an excluded step is known to be incorrect, can the model preserve correct diagnoses and voluntarily revise incorrect ones? Finally, does sensitivity to the list provide evidence for a better choice? The first three comparisons center on failure traces. Mathematics and commonsense questions provide additional settings with known answers for testing the fourth.

Our controlled interventions show that the preceding candidate text alone can change the order of two surviving steps. A paired evaluation then separates gains in consistency from changes in accuracy. Finally, a scoring experiment isolates the information in wins against multiple opponents beyond what the initial scores predict. This design measures separately where an instability occurs, whether it is harmful, and whether a subsequent decision can use it.

## 2 Related Work

Distinguishing a primary failure from its downstream effects is a longstanding problem in multi-agent plan execution (de Jonge, Roos, and Witteveen 2009). Who&When asks which agent caused a failure and when it did so (Zhang et al. 2025). Who&When-Pro provides additional multi-agent failure traces (Liu et al. 2026b), and TraceElephant supplies an external benchmark with decisive-step annotations (Chen et al. 2026). We study the behavior of the final selector once candidate steps have been identified. The execution record remains available even when a step loses its eligibility as an answer.

Prior work studies order sensitivity in decision models and evaluates score aggregation and tree-structured inference (Liu et al. 2026a). Experiments with Jev show that adding a third alternative can change the odds between two existing options (Rajput, Chauhan, and Kosaraju 2026). Candidate-independent attention and independent candidate scoring constrain such interactions (Amit 2026; Teng et al. 2026). Guided Permutation Scoring selectively permutes order-sensitive multiple-choice items (Fatemi et al. 2026). We use tree-structured inference and permutation averaging as stability controls. Our comparison measures how often an admissible exclusion changes an annotated diagnosis, distinguishes correction from a switch forced by removal, and tests whether evidence from reduced lists adds predictive information beyond full-list scores.

## 3 Task and Experimental Design

### 3.1 Attribution and Protected Comparisons

Let $x$ contain the task, the public trace in chronological order, and the diagnostic instruction. An ordered list $C$ identifies the eligible steps by persistent IDs. We ask which step introduced the earliest decisive error, distinguishing the action that caused the problem from a later action that followed its result. Let $a$ be the model's original choice and $g$ the annotated step. Reordering $C$ preserves all options. Deleting a candidate removes its entry from $C$ while preserving its appearance in $x$, its former neighbors' descriptions, and the relative order of the survivors. For the auxiliary tasks, the question text plays the role of $x$ and each answer retains a content ID.

We count a switch when the selected ID changes. If deletion removes $a$, any subsequent choice is forced. To measure voluntary revision, our protected comparisons require both $a$ and $g$ to remain eligible. Among initially correct decisions we count those retained and those lost (*harms*). Among initial errors we count corrections (*recoveries*) and changes to a different error. Net gain in correct answers is recoveries minus harms on the same observations. When we study a fixed pair instead, we require a strict change in the sign of its score difference. This event can occur even if a third candidate wins both lists.

For balanced permutations we first compute a switch fraction within each trace and then average over traces. For distinct single deletions we also report raw comparison counts and the number of affected traces. Unless otherwise noted, intervals for the two follow-up panels are pointwise 95% paired bootstrap intervals from 10,000 draws over whole questions or source task groups within sampling waves. Variants of one item remain together. Where we only give a count, it describes the observed cohort.

### 3.2 Data and Inference

The main diagnostic cohort contains the 134 of 184 original Who&When traces that fit the 8,192-token input limit in full. Two follow-up panels use one trace per source task and disjoint task groups: 42 traces for a position-controlled intervention and 72 for score aggregation. Both panels draw on the original cohort. We audit naturally shortened lists separately on Who&When-Pro and report an external check on TraceElephant. Auxiliary evaluations use AQuA-RAT mathematics (Ling et al. 2017), CommonsenseQA (Talmor et al. 2019), and programmatically verifiable questions. We give each experiment's denominator because one trace can produce several distinct lists.

The primary selectors are the released KEV-4B, 9B, and 27B models (Palmer 2026) (adapter revisions `6cfce5c2`, `b5d8c18e`, and `01b81998`, respectively). The matched backbone control uses Qwen3.5-4B-Base (`1001bb4d`). The tree-structured 4B variant reuses the native weights. The candidate-independent decision model of Amit (2026) (Amit CI) uses its own trained weights. In the December 3–4, 2026 scale and position experiments, native inference used an unmerged adapter, a BF16 backbone, a FP32 pointer head, and temperature 1. We chose the highest-scoring candidate without sampling or text generation. The 9B and 27B position and aggregation experiments ran on one and three 24 GB RTX 3090 GPUs per replica, respectively, with PyTorch 2.6.0, CUDA 12.4, Transformers 5.22.1, and PEFT 0.21.2. The software recorded input lengths and candidate boundaries. Each timed call processed one list after GPU synchronization.

## 4 Experimental Results

### 4.1 Sensitivity to Candidate Order and Content

We place each candidate at different positions in a set of balanced permutations of the full list. On the 134 Who&When traces, mean within-trace switch rates are 44.3%, 37.0%, and 30.8% for 4B, 9B, and 27B. The 27B model changes its choice at least once on 70 of 134 traces. Yet among its 87 initially incorrect diagnoses, 70 never reach the annotated step in any tested permutation. Reordering exposes disagreement on many traces and leaves a substantial set of errors unrecovered.

Starting afresh from the original list, we remove the first incorrect candidate, the last incorrect candidate, or an incorrect candidate selected by a fixed pseudorandom rule. We retain comparisons only if the initial winner and the annotated answer both survive, and count identical deletions only once within an item. Table 1 shows that the direction of revision depends on the task. On Who&When the 21 switches involve 18 distinct traces. Looking only at the net loss of six correct decisions would conceal 13 changes in which incorrect step was blamed. In a separate one-deletion-per-trace protocol, native 4B switches on 8 of 134 traces after a single protected deletion and on 14 after two protected deletions.

**Table 1.** One protected deletion with native KEV-4B. Each pair compares a full list with one distinct reduced list. There are 134 failure traces and 100 questions per auxiliary task. Other denotes a switch between two incorrect candidates.

| Dataset | Pairs | Switch | Harm | Recover | Other |
| --- | ---: | ---: | ---: | ---: | ---: |
| Who&When | 315 | 21 | 7 | 1 | 13 |
| AQuA-RAT | 228 | 32 | 16 | 9 | 7 |
| CommonsenseQA | 232 | 3 | 0 | 1 | 2 |

**A positional control.** Actual deletion changes the text, list length, and positions of later candidates together. We therefore fix two targets $A$ and $B$ to the original top two under 9B and use this same pair for 27B. We select a third candidate $J$ by hashing the item and candidate IDs independently of correctness. We place $J$ before, between, or immediately after the targets, test both target orders, and keep the remaining candidates in their original relative order after the triple. Within each layout, we replace the text of $J$ with neutral text of the same token length. We verify that the text and token spans of $A$ and $B$ are identical before and after replacement.

**Table 2.** Strict reversals of the two targets after rewriting the third candidate (%). We average the two target orders per item, using 42 traces and 96 mathematics questions. Diff. is before minus after, in percentage points.

| Dataset | KEV | Before | Between | After | Diff. [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Who&When | 9B | 13.1 | 11.9 | 0 | 13.1 [4.8, 22.6] |
|  | 27B | 6.0 | 2.4 | 0 | 6.0 [1.2, 10.7] |
| AQuA-RAT | 9B | 18.2 | 12.0 | 0 | 18.2 [12.5, 24.5] |
|  | 27B | 17.7 | 11.5 | 0 | 17.7 [12.0, 24.0] |

A preceding replacement reverses the relative order of the two target steps in 13.1% of 9B comparisons and 6.0% of 27B comparisons on Who&When (Table 2). A replacement after both targets yields no observed reversals in either cohort. Actually deleting a preceding $J$ reverses the pair on 14.3% and 13.1% of the Who&When comparisons, respectively, versus zero after both targets. The replacement experiment isolates a change in the preceding text at fixed target positions. Physical deletion also shifts positions, so the two rates do not identify additive contributions.

**Localization at the scoring head.** In 63 Who&When-Pro traces for which the search procedure produced a smaller list while preserving the trace and the survivors' relative order, 69 candidate pairs survived in both lists. Native KEV-4B strictly reversed 17 of those pairs. The matched Qwen base model reversed 23 and 21 under two opposite assignments of answer letters. The base model is also sensitive to the reduced list, although the identity of the reversed pair depends on how choices are read out. For KEV, the pointer head combines a final decision vector with one representation per candidate. Across all 17 reversed pairs, substituting the reduced-list candidate representations while keeping the full-list decision vector reproduced the reversal. Substituting only the decision vector reproduced none. This intervention locates the change at an input to the scoring head and leaves its upstream origin unresolved.

Taken together, the interventions identify two effects. Changing the whole list can alter the selected step. Under the tighter positional control, changing the wording of a single earlier option can reverse the order of two otherwise identical targets. An option receiving little probability can thus influence the comparison that determines the diagnosis.

### 4.2 Stability under Permutation and Deletion

**Independent candidate encoding.** A native causal encoder allows later candidates to attend to earlier ones. We adapt tree-structured inference (Liu et al. 2026a) to the frozen KEV-4B weights. Each candidate has a separate branch attending to the same task and trace, and the branches meet at the final decision position. Reversing all candidates changes 63 of 134 native diagnoses and none of the 134 tree-structured diagnoses. We also compare all three implementations on 225 identical single-deletion lists for which each model's own initial choice and the annotated answer survive. Native KEV switches 16 times, tree-structured KEV never switches, and Amit CI (`cb37a7c8`) switches once in BF16. A targeted FP32 rerun of the BF16 switch cases for Amit across tasks reproduced none of those switches. Native and tree-structured KEV each score 26/134 on the original order, compared with 16/134 for Amit. An overall agreement in correct counts does not require agreement on which items were correct.

Architectures also differ on a common set of 24 short register-arithmetic programs. Reversal preserves all 24 choices for Jeva-4B, 17 for Clef-27B, 13 for SanSi-2.6B at eight recurrent steps, and nine for Tacit-1.7B. Jeva originally answered ten of the 24 correctly. Its perfect agreement under reversal therefore includes 14 persistent errors. This comparison describes behavior on a common input set. Training and architecture both vary across these releases.

**Permutation averaging.** An alternative requires access only to candidate scores. For a list of $K$ candidates, we make $B=\min(5,K)$ calls. Starting at the given order, we rotate by $\lfloor tK/B\rfloor$ positions for $t=0,\ldots,B-1$. We align the raw scores by candidate ID, average each candidate's scores, and select the maximum. To measure dependence on the starting order, we retrospectively matched 72 Who&When traces across two archives. For each trace we formed the same aggregation once from the original order and once from the complete reversal. Original input fingerprints and original candidate scores agreed across archives. Figure 2 shows what changed on individual traces. On 9B, averaging resolved 21 disagreements and introduced two, reducing the total from 35 to 16. On 27B, it resolved 14 and introduced four, reducing the total from 27 to 17. Thus some traces became sensitive to the starting order even as disagreement fell overall.

![Counts of traces gaining, losing, or retaining agreement under permutation averaging](figures/diagnosis_stability.png)

**Figure 2.** Effect of rotation averaging on agreement between original and reversed starting orders. Each of 72 Who&When traces contributes once per model. Agreement means that the two starting orders lead to the same selected step, irrespective of its correctness.

**Table 3.** Correct answers at equal call budgets on 72 traces and 240 mathematics questions. Orig. repeats the original order, Rot. averages rotations, and Mix replaces two rotations with deletions. Gain is relative to Orig., in percentage points.

| Dataset | KEV | Orig. | Rot. | Mix | Rot. gain [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Who&When | 9B | 14 | 17 | 15 | $+4.2$ [$-1.4$, 9.8] |
|  | 27B | 27 | 26 | 27 | $-1.4$ [$-8.3$, 5.6] |
| AQuA-RAT | 9B | 117 | 130 | 131 | $+5.4$ [1.7, 9.2] |
|  | 27B | 130 | 148 | 136 | $+7.5$ [3.3, 12.1] |

On a task-group-disjoint panel from the positional experiment, we compare rotation against two alternatives with the same call budget. One repeats the original input. All repeated original scores matched exactly. The other replaces the last two rotations with nested, label-blind deletions of one and two candidates. It still selects from the full original list. Each visible candidate receives an update proportional to its current score minus its original score, both centered over the same visible set. We divide the update by $B$ and add it to the original score. An omitted candidate receives zero update for that call. This rule reduces to ordinary score averaging on complete rotations, up to a constant shared by all candidates.

Table 3 reports accuracy under the same budget. On the 72 traces, 9B rotation gains three correct diagnoses, while 27B rotation recovers three and harms four, a net loss of one. The mixed 27B method recovers two and harms two. On AQuA-RAT, 27B rotation instead recovers 24 and harms six. Replacing two rotations with deletions costs 12 correct answers relative to rotation alone.

Independent encoding and permutation averaging both made the resulting diagnosis less dependent on presentation. The accuracy comparisons establish the limit of that result on failure traces. More reproducible choices included persistent errors.

### 4.3 Retention and Voluntary Correction after Pruning

We first give each model one deletion per trace. We exclude the gold step and that model's original winner from the set of removable candidates. From the remaining candidates we remove one by a fixed hash, by highest original score, or by lowest original score. The protected candidates can differ across models. This protocol gives each trace equal weight within a rule and permits an initially wrong model to change its mind voluntarily.

**Table 4.** A single protected deletion per Who&When trace. Of 134 initial KEV-4B diagnoses, 26 were correct and 108 were wrong for each selector. Retentions and harms divide the 26 initial successes. Recoveries come from the 108 initial errors.

| Selector and deletion | Retain | Harm | Recover | Correct |
| --- | ---: | ---: | ---: | ---: |
| Native, fixed hash | 23 | 3 | 1 | 24 |
| Native, highest score | 25 | 1 | 3 | 28 |
| Native, lowest score | 23 | 3 | 1 | 24 |
| Tree, fixed hash | 26 | 0 | 0 | 26 |

The fixed native rule retains 23/26 correct diagnoses and recovers 1/108 initial errors (Table 4). Removing the highest-scoring eligible incorrect step recovers three and harms one. Removing the lowest-scoring eligible step recovers one and harms three. The tree-structured selector retains all 26 original successes but recovers none of 108 errors. The highest-score rule has a positive net count on this cohort. Implementing it as tested requires knowing which candidates are incorrect.

When a list is shortened to two candidates and only the annotated step is required to survive, 27B accuracy averaged by trace rises from 35.1% to 66.0% (134 traces, 268 reduced lists). Among lists retaining both the annotated step and the initial choice, it changes from 64.4% to 62.3% (73 traces, 120 lists). The two baseline accuracies describe different eligible cases. The larger gain includes cases where the filter eliminates the previous wrong answer. It measures the combined filter and selector, whereas the protected comparison measures the selector's ability to revise an answer still on offer.

**Multi-view selectors.** We separately compare a single native KEV-4B decision with a multi-view method chosen on validation questions for each task. For each method we rerun its entire decision rule on the full list and on each externally reduced list. We average equally across four deletion conditions: removing the first, last, or a hash-selected incorrect option, or removing a hash-selected subset of incorrect options of size approximately 40% of the list. All four retain the gold answer and allow removal of an incorrect original choice. Harm and recovery rates are conditional on each method's own full-list successes and errors. On 48 commonsense questions, the harm rate falls from 2.1% to zero and the recovery rate rises from 10.4% to 25.0%, although full-list accuracy falls from 36/48 to 33/48. On 48 mathematics questions, harm falls from 9.6% to 2.9% while recovery also falls, from 26.1% to 22.7%. Neither rate improves on the 16 attribution traces in this comparison.

A separate mathematics experiment tested what happens when preserving an initial success takes priority. Four rules fitted on historical mathematics questions sought to keep harms below 1% of initial successes. None changed a single answer on 600 held-out questions. A less restrictive rule using original, permuted, and reduced-list scores increased the correct count from 274 to 289. The net gain comprised 30 recoveries and 15 harms. A bound on harm alone can thus reward a model for doing nothing.

These comparisons show why the fate of the original winner matters. On the attribution cohort, correcting a wrong answer was possible with that answer still available, but even the best net count in Table 4 included a new error. Conversely, preserving every initially correct diagnosis also left every original error in place under the fixed rule. We find no reliable joint improvement in retention and voluntary recovery on independent failure traces.

### 4.4 Using Instability to Reassess a Decision

On each of 96 AQuA-RAT questions, we record KEV-4B's original winner and test four reduced lists, each omitting a different alternative and retaining that winner. Among the 43 questions on which the original winner lost first place at least once, its initial answer was wrong on 31 (72.1%). Among the 53 on which it remained first, only 11 initial answers were wrong (20.8%). On 96 CommonsenseQA questions the corresponding error rates were 8/14 (57.1%) and 14/82 (17.1%). Loss of first place therefore identifies groups with elevated risk. The challenger itself can be unreliable. In a separate set of 36 mathematics cases where the original runner-up overtook the winner, the initial winner was correct in 13, the runner-up in five, and another candidate in 18.

**Two-order win rate.** We test whether a candidate's advantage survives a change of opponent and presentation order. For a five-option question we partition the ten unordered option pairs into two complementary sets of five, with two opponents per candidate in each set. The assignment is fixed by item ID. For each pair we run both orders. A candidate earns a win only if it strictly outscores its opponent in both calls. A tie or a split decision gives neither candidate a win. The *two-order win rate* is the fraction of its two opponents a candidate beats by this criterion. Scoring one comparison set uses one full-list call and ten binary calls.

The comparison controls for an obvious alternative explanation. A candidate might often win because its assigned opponents were weak to begin with. For candidate $i$, let $z_i$ be its original score and $N_i$ its two opponents. We estimate its expected advantage as the mean of $\sigma(z_i-z_j)$ over $j\in N_i$, where $\sigma$ is the logistic function. A five-way softmax regression uses the original log probability, rank, margin against the strongest alternative, and this estimated advantage. A second regression adds the observed two-order win rate. Both share feature coefficients across candidates, center features within questions, scale by historical root-mean-square values, and use fixed $L_2$ regularization of 0.1. Both are fitted on the same 212 historical AQuA-RAT questions using the first opponent set. We freeze the coefficients and scales and apply each rule with the complementary opponent set on two separate evaluation cohorts. Neither evaluation cohort contributes to fitting.

**Table 5.** Adding the two-order win rate to the fitted baseline. The paired accuracy gains are 3.44 percentage points [1.80, 5.16] on AQuA-RAT and 5.42 [2.08, 8.75] on matched mathematics (95% intervals).

| Cohort | Base | + Wins | Recover | Harm |
| --- | ---: | ---: | ---: | ---: |
| AQuA-RAT ($n=1{,}280$) | 615 | 659 | 81 | 37 |
| Matched math ($n=480$) | 159 | 185 | 55 | 29 |

The extended rule gains 44 correct answers on 1,280 AQuA-RAT training-split items, deduplicated against the historical questions by stem and numerical template, and 26 on 480 verifiable mathematics items (Table 5). The latter comprise 96 blocks of five questions. Within a block, the five questions present exactly the same ordered answer texts, and each position is correct once. A fixed rule using only those texts and positions would answer exactly one question per block correctly. On both cohorts, the gains are relative to a fitted baseline that already knows the original scores and the estimated strength of the assigned opponents. For comparison, native single-call KEV-4B scores 612 and 160 on the same cohorts. The intervals use 10,000 paired draws of whole questions within panels for AQuA-RAT and whole five-question blocks within family and panel for the matched data.

Losing first place identifies groups of answers with elevated error rates on mathematics and commonsense questions. It supplies little reason to adopt any particular challenger. The two-order win rate supplies candidate-specific evidence, improving final selection on both mathematics cohorts. Its contribution to step selection in an execution trace remains unmeasured.

## 5 Discussion and Limitations

Suppose a dependency analysis removes a step and the final diagnosis improves. A planner benefits from knowing whether the search eliminated the previous wrong choice or whether the selector reconsidered two still-feasible explanations. Logging the original choice, its survival, and the chosen step after filtering makes that distinction observable. Figure 1 illustrates the converse outcome. A sound exclusion moves attention from the coordinator that introduced the wrong answer to the agent that had answered correctly. Our benchmark outcome is agreement with a decisive-step annotation. Establishing the value of a diagnosis for repair would require intervening at that step, rerunning the downstream execution, and measuring completion or saved work.

Input length restricts the main diagnostic cohort, and the 42- and 72-trace panels share its source population. On the independent TraceElephant data only seven distinct tasks enter the accuracy comparison. At 27B, the original order and pure rotation each answer two correctly, and the mixed rule answers three. One case changes this comparison materially. The fixed-position replacement identifies an effect of a particular change of preceding text. The pointer intervention locates a change at the final layer's input. Neither determines where that difference first arose within the encoder. Backbone and training configuration also vary with the size of the KEV release. For the mathematics study, the two evaluation cohorts had been used in an earlier wording experiment, but their responses to the new opponent comparisons were withheld until both scoring rules had been fixed. Exposure of public questions during foundation-model pretraining is unknown.

For 27B on Who&When, mean time per trace increases from 4.18 seconds for one decision to 20.75 seconds for rotation and averaging on our hardware. The win-rate feature requires eleven calls per five-option item, and a long execution can offer many more potential opponents. A direct test for diagnosis would use independent traces, match inference budgets for pairwise comparison and full-list rotation, and compare voluntary recoveries at a common harm rate. This comparison would determine whether the extra calls recover enough missed causes to justify the cost.

## 6 Conclusion

The choice of a repair candidate depends on how the suspects are presented. On Who&When, removing a known incorrect step could overturn a correct diagnosis even when the same evidence and the correct step remained available. Independent candidate encoding and permutation averaging made selections more consistent. Tracking each trace through the change also exposed the cost of preserving the initial judgment. The most stable selector retained every initial error in the fixed-deletion experiment.

Instability nevertheless carries information about both the initial choice and its alternatives. Loss of the original lead marked a group with higher error rates. Adding each candidate's performance against several opponents in both orders improved answer selection on two mathematics cohorts. The corresponding test for an execution monitor is whether, at the same inference budget and risk of losing a correct diagnosis, this evidence recovers more responsible steps on new failures.

## References

- Amit, G. 2026. Permutation-robust decision modeling with candidate-independent block-causal attention. *arXiv preprint arXiv:2610.01601*. [Source](https://arxiv.org/abs/2610.01601)
- Chen, M.; Wang, J.; Mu, F.; Wang, Y.; Liu, Z.; Feng, H.; Wang, Q. 2026. Seeing the whole elephant: A benchmark for failure attribution in LLM-based multi-agent systems. *Proceedings of the 64th annual meeting of the association for computational linguistics (volume 1: Long papers)*, 19888–19905. [Source](https://aclanthology.org/2026.acl-long.912/)
- de Jonge, F.; Roos, N.; Witteveen, C. 2009. Primary and secondary diagnosis of multi-agent plan execution. *Autonomous Agents and Multi-Agent Systems*, 18(2), 267–294. [Source](https://link.springer.com/article/10.1007/s10458-008-9045-x)
- Fatemi, M. S.; Shi, Z.; Mueller, K.; Ma, T. 2026. Guided permutation scoring (GPS): Option-order permutation for multiple-choice question answering. *Findings of the association for computational linguistics: EMNLP 2026*, 27294–27313. [Source](https://aclanthology.org/2026.findings-emnlp.1290/)
- Ling, W.; Yogatama, D.; Dyer, C.; Blunsom, P. 2017. Program induction by rationale generation: Learning to solve and explain algebraic word problems. *Proceedings of the 55th annual meeting of the association for computational linguistics (volume 1: Long papers)*, 158–167. [Source](https://aclanthology.org/P17-1015/)
- Liu, B.; Go, D.; Zalouk, S.; Weinberger, K. Q. 2026a. Reducing order sensitivity in decision models. *arXiv preprint arXiv:2611.31174*. [Source](https://arxiv.org/abs/2611.31174)
- Liu, J.; Xi, H.; Zhang, S.; Zeng, Y.; Yue, T.; Wang, C.; Kang, J.; Wu, Q.; Wang, H. 2026b. Who&When Pro: Can LLMs really attribute failures in AI agents?. *arXiv preprint arXiv:2607.09996*. [Source](https://arxiv.org/abs/2607.09996)
- Palmer, J. 2026. Kev-4B: A calibrated decision model on Qwen3.5-4B. *Hugging Face model card*. [Source](https://huggingface.co/jaredpalmer/kev-4b)
- Rajput, D.; Chauhan, N.; Kosaraju, S. 2026. Does a hosted decision model respect irrelevant alternatives? A pre-registered test of option-set dependence in Jev. *arXiv preprint arXiv:2610.16655*. [Source](https://arxiv.org/abs/2610.16655)
- Talmor, A.; Herzig, J.; Lourie, N.; Berant, J. 2019. CommonsenseQA: A question answering challenge targeting commonsense knowledge. *Proceedings of the 2019 conference of the north american chapter of the association for computational linguistics: Human language technologies, volume 1 (long and short papers)*, 4149–4158. [Source](https://aclanthology.org/N19-1421/)
- Teng, Y. L.; Huang, J.; Cai, J.; Deng, Y.; An, B. 2026. Prism-1: Position- and rival-independent scoring for system one models. *arXiv preprint arXiv:2610.22066*. [Source](https://arxiv.org/abs/2610.22066)
- Zhang, S.; Yin, M.; Zhang, J.; Liu, J.; Han, Z.; Zhang, J.; Li, B.; Wang, C.; Wang, H.; Chen, Y.; Wu, Q. 2025. Which agent causes task failures and when? On automated failure attribution of LLM multi-agent systems. *Proceedings of the 42nd international conference on machine learning*, 267, 76583–76599. [Source](https://proceedings.mlr.press/v267/zhang25cq.html)
