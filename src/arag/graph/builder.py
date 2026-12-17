"""Assemble and compile the LangGraph workflow."""
import sqlite3

from langgraph.graph import END, START, StateGraph

from arag.config import settings
from arag.graph import edges
from arag.graph import nodes as n
from arag.graph.state import AgentState


def build_workflow() -> StateGraph:
    g = StateGraph(AgentState)
    for name in ["start", "classify", "retrieve", "grade_documents", "rewrite_query", "generate", "grade_answer",
                 "resolve_slots", "clarify", "check_prerequisites", "explain_eligibility", "draft_email",
                 "human_review", "send_email", "email_cancelled", "direct_answer", "out_of_scope", "finalize"]:
        g.add_node(name, getattr(n, name))

    g.add_edge(START, "start")
    g.add_edge("start", "classify")
    g.add_conditional_edges("classify", edges.route_by_intent,
                            ["retrieve", "resolve_slots", "direct_answer", "out_of_scope"])
    # RAG branch with a cyclic self-correction loop
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges("grade_documents", edges.after_doc_grading, ["generate", "rewrite_query"])
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("generate", "grade_answer")
    g.add_conditional_edges("grade_answer", edges.after_answer_grading, ["finalize", "rewrite_query"])
    # slot filling with HITL clarification loop
    g.add_conditional_edges("resolve_slots", edges.after_slots,
                            ["clarify", "check_prerequisites", "draft_email", "finalize"])
    g.add_edge("clarify", "resolve_slots")
    # tool branch
    g.add_edge("check_prerequisites", "explain_eligibility")
    g.add_edge("explain_eligibility", "finalize")
    # e-mail branch with HITL approval (and revise loop)
    g.add_edge("draft_email", "human_review")
    g.add_conditional_edges("human_review", edges.after_review, ["send_email", "draft_email", "email_cancelled"])
    g.add_edge("send_email", "finalize")
    g.add_edge("email_cancelled", "finalize")
    # direct branches
    g.add_edge("direct_answer", "finalize")
    g.add_edge("out_of_scope", "finalize")
    g.add_edge("finalize", END)
    return g


def build_graph(checkpointer=None):
    """Compiled graph. Default checkpointer: SQLite file, so paused (interrupted)
    conversations survive an app restart and can be resumed by thread_id."""
    if checkpointer is None:
        from langgraph.checkpoint.sqlite import SqliteSaver

        settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
        checkpointer = SqliteSaver(sqlite3.connect(settings.checkpoint_db, check_same_thread=False))
    return build_workflow().compile(checkpointer=checkpointer)
