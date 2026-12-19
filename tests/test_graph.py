"""Graph structure and routing logic, without calling the LLM."""
from arag.graph import edges
from arag.graph.builder import build_workflow
from arag.ingestion.ingest import load_all

CFG = {"configurable": {"max_retries": 2}}


def test_graph_compiles_with_expected_nodes():
    g = build_workflow().compile()
    nodes = set(g.get_graph().nodes)
    assert {"classify", "retrieve", "grade_documents", "rewrite_query", "clarify", "human_review"} <= nodes


def test_intent_routing():
    for intent, target in [("regulation", "retrieve"), ("eligibility", "resolve_slots"),
                           ("advisor_email", "resolve_slots"), ("general", "direct_answer"),
                           ("out_of_scope", "out_of_scope")]:
        assert edges.route_by_intent({"intent": intent}) == target


def test_self_correction_loop_is_bounded():
    s = {"relevant_ids": [], "retries": 0}
    assert edges.after_doc_grading(s, CFG) == "rewrite_query"
    s["retries"] = 2
    assert edges.after_doc_grading(s, CFG) == "generate"  # stop retrying
    ok = {"grade": {"grounded": True, "answers_question": True}, "retries": 0}
    assert edges.after_answer_grading(ok, CFG) == "finalize"
    bad = {"grade": {"grounded": False, "answers_question": True}, "retries": 1}
    assert edges.after_answer_grading(bad, CFG) == "rewrite_query"


def test_hitl_edges():
    assert edges.after_slots({"missing_slots": ["program"], "clarifications": 0, "intent": "eligibility"}) == "clarify"
    assert edges.after_slots({"missing_slots": [], "intent": "eligibility"}) == "check_prerequisites"
    assert edges.after_slots({"missing_slots": [], "intent": "advisor_email"}) == "draft_email"
    assert edges.after_review({"email_status": "approve"}) == "send_email"
    assert edges.after_review({"email_status": "revise"}) == "draft_email"
    assert edges.after_review({"email_status": "reject"}) == "email_cancelled"


def test_ingestion_chunks():
    docs = load_all()
    ids = [d.metadata["doc_id"] for d in docs]
    assert len(ids) == len(set(ids))
    assert "art-11" in ids and "course-CAI3103" in ids and "program-AI" in ids
    assert sum(d.metadata["type"] == "regulation" for d in docs) == 24
