"""Thin runtime API over the compiled graph, shared by the UI, CLI and evaluation."""
from langchain_core.messages import HumanMessage
from langgraph.types import Command


def config_for(thread_id: str, **overrides) -> dict:
    return {"configurable": {"thread_id": thread_id, **overrides}}


def stream_turn(graph, thread_id: str, message: str | None = None, resume=None, profile: dict | None = None, **overrides):
    """Yield (node_name, update) pairs for one user turn, or for resuming a paused one.
    An interrupt is yielded as ("__interrupt__", payload)."""
    if resume is not None:
        inp = Command(resume=resume)
    else:
        inp = {"messages": [HumanMessage(message)]}
        if profile is not None:
            inp["profile"] = profile
    for chunk in graph.stream(inp, config_for(thread_id, **overrides), stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                yield node, update[0].value
            else:
                yield node, update or {}


def pending_interrupt(graph, thread_id: str):
    """Payload of the interrupt the thread is paused on, or None."""
    snap = graph.get_state(config_for(thread_id))
    for task in snap.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def run_to_end(graph, thread_id: str, message: str, profile=None, auto_resume=None, **overrides) -> dict:
    """Non-interactive helper (evaluation/tests): runs a turn; on an interrupt,
    resumes with auto_resume(payload) if given, else stops paused. Returns final state values."""
    events = list(stream_turn(graph, thread_id, message, profile=profile, **overrides))
    while auto_resume and events and events[-1][0] == "__interrupt__":
        events = list(stream_turn(graph, thread_id, resume=auto_resume(events[-1][1]), **overrides))
    return graph.get_state(config_for(thread_id)).values
