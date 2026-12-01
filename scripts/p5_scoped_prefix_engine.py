"""Use the unchanged prefix engine with a process-local scoped prompt formatter."""
import p5_prefix_engine as engine
from p5_reasoning_prompt_scoped import qwen_prompt


def predict(*args,**kwargs):
    # HTTPServer and the model are single-concurrency. Only this new server process
    # imports this adapter; original running servers and files are unaffected.
    original=engine.qwen_prompt
    try:
        engine.qwen_prompt=qwen_prompt
        return engine.predict(*args,**kwargs)
    finally:
        engine.qwen_prompt=original
