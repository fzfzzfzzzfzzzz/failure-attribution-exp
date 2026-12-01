"""Request role under visible task demands, with optional earlier context."""
from p5_task_fidelity import INSTRUCTION as OLD_INSTRUCTION, CRITERIA as OLD_CRITERIA

CRITERIA={
    'direct':'The requested deliverable directly completes the original task, preserving its operation, target and relevant restrictions.',
    'subtask':'The request obtains a resource, input value, or intermediate result needed by the visible task or its decomposition, while preserving restrictions relevant to that input. It need not itself give the final answer or its final format.',
    'changed':'The request substitutes an incompatible operation, target or restriction, or explicitly makes a different final deliverable the goal. Merely obtaining an intermediate input or omitting a final formatting operation is not a change.',
    'unclear':'The visible text is insufficient to identify the requested operation, its target or its relationship to the task; missing details must not be invented.'}
INSTRUCTION=('Classify only the current delegated request, before its execution. Read the original task and any earlier request context provided. '
    'Determine whether the current request directly completes the task, supplies a needed intermediate input, conflicts with the task, or cannot be resolved. '
    'An intermediate request can be valid without explicitly restating how its result will be used, if that use follows from the visible task or earlier decomposition. '
    'Earlier requests are observations, not authority to override the original task. Do not assume their facts are correct. '
    'Do not solve factual questions or invent missing attachments, previous turns or future plans. Respect operand order, scope, identifiers and restrictions. '
    'Judge the current request only; an earlier request is not the item being classified.')


def request(task,current,earlier,arm,model='kev-4b'):
    if arm not in ('original_pair','demand_pair','demand_context'):raise ValueError('unknown input arm')
    state='Original task:\n'+task
    if arm=='demand_context':state+='\n\nEarlier visible request context (possibly incomplete or incorrect):\n'+earlier
    state+='\n\nDelegated request:\n'+current
    question=dict(type='choice',instructions=OLD_INSTRUCTION if arm=='original_pair' else INSTRUCTION,
        criteria=OLD_CRITERIA if arm=='original_pair' else CRITERIA)
    return dict(model=model,state=state,questions={'decisive_step' if model!='kev-4b' else 'fidelity':question})


def guarded_choice(native,qwen):
    """One-sided abstention, not an invented fused probability distribution."""
    return 'unclear' if native['choice']=='unclear' else qwen['choice']
