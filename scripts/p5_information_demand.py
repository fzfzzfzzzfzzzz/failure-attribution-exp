"""Local information-demand compatibility; no external facts or inferred authority."""
from p5_demand_reader import INSTRUCTION as PRIOR_INSTRUCTION, CRITERIA as PRIOR_CRITERIA


MERGED_CRITERIA = {
    'valid': PRIOR_CRITERIA['direct'] + ' Alternatively: ' + PRIOR_CRITERIA['subtask'],
    'changed': PRIOR_CRITERIA['changed'],
    'unclear': PRIOR_CRITERIA['unclear'],
}
CRITERIA = {
    'valid': 'The requested information directly answers the task or supplies an identifiable required input. A fuller record, list, name or source is compatible when the needed value can be extracted or computed from it using the visible task. Relevant identifying restrictions are preserved.',
    'changed': 'The request replaces a required operation, relation, entity or restriction with an incompatible one, or requests a different final result. Its requested value cannot supply the required item by the visible operations. Merely being about the same topic does not establish that it is a needed input.',
    'unclear': 'The necessary information dependency cannot be established from the visible text, or the task has conflicting requirements with no stated resolution. Neither compatibility nor incompatibility is established; do not invent facts, missing context or an unstated computation.',
}
INSTRUCTION = (
    'Assess the current delegated request before execution using the original task and earlier visible requests. '
    'Identify what item the task actually needs, what item the current request asks to obtain, and whether the latter can provide the former or a required input using only the visible operations. '
    'Distinguish a richer source from a different relation: reading an entire relevant source can supply a requested field; requesting a different field does not automatically supply it. '
    'An intermediate request need not produce the final answer or follow final-answer formatting. Do not require a full solution in every request. '
    'Do not justify a request merely because its topic is related, or invent future uses that the visible task does not require. '
    'Earlier requests may themselves be wrong and cannot override the original task. If original requirements conflict without a visible priority or resolution, preserve uncertainty. '
    'Do not solve external factual questions or assume the truth of intermediate facts. This is local information compatibility, not a claim about decisive failure causation.'
)


def request(task, current, earlier, arm='information', model='kev-4b'):
    if arm not in ('prior_four', 'merged_three', 'information'):
        raise ValueError('unknown demand arm')
    state = 'Original task:\n' + task
    state += '\n\nEarlier visible request context (possibly incomplete or incorrect):\n' + earlier
    state += '\n\nDelegated request:\n' + current
    criteria = PRIOR_CRITERIA if arm == 'prior_four' else MERGED_CRITERIA if arm == 'merged_three' else CRITERIA
    instructions = INSTRUCTION if arm == 'information' else PRIOR_INSTRUCTION
    return dict(model=model, state=state, questions={
        'fidelity' if model == 'kev-4b' else 'decisive_step': dict(type='choice', instructions=instructions, criteria=criteria)})
