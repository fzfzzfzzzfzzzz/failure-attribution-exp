"""Budgeted prefix closing, following ThinkJev (MIT, see vendor/thinkjev/LICENSE).

EARLY_STOP text from ding-xiaolu/ThinkJev, commit e91fc483998490a15c02cd9900d8e55d4acf84c5.
Copyright (c) 2026 The ThinkJev Authors. License copied to this experiment's inputs.
"""
EARLY_STOP=(
    '\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n'
    '</think>\n\n'
)
CHECKPOINTS=(0,128,512,1024)


def closed_prefix(prompt,thought,budget,end_think,eos,closing,separator):
    cut=list(thought[:budget])
    if end_think in cut:
        cut=cut[:cut.index(end_think)+1]
        return prompt+cut+separator,dict(ending='natural',thought_tokens=len(cut))
    if eos in cut:cut=cut[:cut.index(eos)]
    return prompt+cut+closing,dict(ending='forced',thought_tokens=len(cut))
