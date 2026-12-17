"""Conditional edges: every routing decision of the graph lives here."""
from langchain_core.runnables import RunnableConfig

from arag.config import settings


def _max_retries(config: RunnableConfig) -> int:
    return (config or {}).get("configurable", {}).get("max_retries", settings.max_retries)


def route_by_intent(state) -> str:
    return {
        "regulation": "retrieve",
        "eligibility": "resolve_slots",
        "advisor_email": "resolve_slots",
        "general": "direct_answer",
        "out_of_scope": "out_of_scope",
    }[state["intent"]]


def after_doc_grading(state, config: RunnableConfig) -> str:
    """Self-correction #1: no relevant chunk -> rewrite the query and retrieve again."""
    if state["relevant_ids"]:
        return "generate"
    return "rewrite_query" if state["retries"] < _max_retries(config) else "generate"


def after_answer_grading(state, config: RunnableConfig) -> str:
    """Self-correction #2: answer not grounded / not answering -> re-retrieve with a better query."""
    g = state["grade"]
    if g.get("grounded") and g.get("answers_question"):
        return "finalize"
    return "rewrite_query" if state["retries"] < _max_retries(config) else "finalize"


def after_slots(state) -> str:
    if state["missing_slots"]:
        return "clarify" if state.get("clarifications", 0) < 2 else "finalize"
    return "check_prerequisites" if state["intent"] == "eligibility" else "draft_email"


def after_review(state) -> str:
    return {"approve": "send_email", "revise": "draft_email"}.get(state["email_status"], "email_cancelled")
