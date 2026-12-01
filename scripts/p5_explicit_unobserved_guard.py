"""Narrow public-text availability guard, not a general natural-language verifier."""
import re
from p5_operation_span_parser import lexical_events

CALL = re.compile(r'^\s*I\s+(?:ran|invoked|called|executed)\b.{0,70}\b(?:external|hidden|unseen)\s+(?:transformation|transformer|operation|routine)\b',re.I)
MISSING = re.compile(r'\b(?:implementation|code|transformation)\s+and\s+(?:(?:its|the)\s+)?(?:output|result)\s+(?:are|is)\s+(?:not\s+(?:included|recorded|available|shown)|missing|unavailable)\b',re.I)


def unobserved(body):
    call=CALL.search(body);missing=MISSING.search(body)
    # Concrete supported assignment/copy statements can establish a property
    # even when a separate output is absent. Do not override such observations.
    if not call or not missing or lexical_events(body):return None
    return dict(rule='explicit_unseen_transform_with_implementation_and_output_unavailable',
        call_span=[call.start(),call.end()],call_text=call[0],
        absence_span=[missing.start(),missing.end()],absence_text=missing[0],
        limitation='Recognizes this narrow public wrapper only; absence of a match never proves availability.')
