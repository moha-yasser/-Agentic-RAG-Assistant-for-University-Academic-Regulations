"""Graph nodes. Each node reads the state and returns a partial update.

Every node appends one entry to `trace`, which the UI renders as the
step-by-step reasoning path (routing, grading, rewrites, HITL pauses).
"""
import json
import time
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import BaseModel

from arag import prompts
from arag.config import settings
from arag.llm import get_llm, structured, text_of
from arag.retrieval import search
from arag.router.intent_router import complexity, route
from arag.tools import prerequisites as prq


def _cfg(config: RunnableConfig, key: str, default):
    return (config or {}).get("configurable", {}).get(key, default)


def _log(state, node: str, t0: float, **info) -> list[dict]:
    return state.get("trace", []) + [{"node": node, "ms": round((time.perf_counter() - t0) * 1000), **info}]


def _ask(prompt: str) -> str:
    return text_of(get_llm().invoke(prompt))


# ---------------------------------------------------------------- entry / routing
def start(state):
    question = next(m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
    return {
        "question": question, "search_query": question, "retries": 0, "documents": [], "relevant_ids": [],
        "grade": {}, "tool_result": {}, "email_draft": "", "email_feedback": "", "email_status": "",
        "answer": "", "target_courses": [], "missing_slots": [], "clarifications": 0,
        "profile": state.get("profile") or {},
        "trace": [{"node": "start", "ms": 0, "question": question}],
    }


def classify(state, config: RunnableConfig):
    t0 = time.perf_counter()
    r = route(state["question"], _cfg(config, "router_mode", None))
    cx = complexity(state["question"])
    return {
        "intent": r["intent"], "route_source": r["source"], "route_confidence": r["confidence"], "complexity": cx,
        "trace": _log(state, "classify", t0, intent=r["intent"], source=r["source"],
                      confidence=round(r["confidence"], 3), complexity=cx),
    }


# ---------------------------------------------------------------- RAG branch + self-correction
def retrieve(state):
    t0 = time.perf_counter()
    k = settings.top_k_complex if state.get("complexity") == "complex" else settings.top_k
    docs = search(state["search_query"], k)
    return {"documents": docs, "trace": _log(state, "retrieve", t0, query=state["search_query"], k=k,
                                             hits=[(d["doc_id"], d["score"]) for d in docs])}


class RelevantChunks(BaseModel):
    interpretation: str  # forces the grader to decode Franco/dialect before judging
    relevant_ids: list[str]


def grade_documents(state):
    t0 = time.perf_counter()
    chunks = "\n\n".join(f"[{d['doc_id']}] {d['content'][:900]}" for d in state["documents"])
    out = structured(RelevantChunks).invoke(
        prompts.GRADE_DOCUMENTS.format(question=state["question"], chunks=chunks))
    retrieved = [d["doc_id"] for d in state["documents"]]
    keep = [i for i in retrieved if i in set(out.relevant_ids)]  # drop hallucinated ids, keep rank order
    return {"relevant_ids": keep, "grade": {"docs_relevant": bool(keep), "interpretation": out.interpretation},
            "trace": _log(state, "grade_documents", t0, interpretation=out.interpretation, kept=keep, dropped=[i for i in retrieved if i not in keep])}


def rewrite_query(state):
    t0 = time.perf_counter()
    interp = (state.get("grade") or {}).get("interpretation") or state["question"]
    q = _ask(prompts.REWRITE.format(question=state["question"], interpretation=interp, query=state["search_query"]))
    retries = state.get("retries", 0) + 1
    return {"search_query": q, "retries": retries,
            "trace": _log(state, "rewrite_query", t0, new_query=q, retry=retries)}


def _context(state) -> str:
    keep = set(state.get("relevant_ids") or [])
    return "\n\n".join(f"[{d['doc_id']}] {d['content']}" for d in state["documents"] if d["doc_id"] in keep)


def _interpreted(state) -> str:
    interp = (state.get("grade") or {}).get("interpretation")
    return f"{state['question']}\n(meaning: {interp})" if interp else state["question"]


def generate(state):
    t0 = time.perf_counter()
    ctx = _context(state) or "(no relevant passages were found)"
    answer = _ask(prompts.ANSWER_RAG.format(context=ctx, question=_interpreted(state), language_rule=prompts.LANGUAGE_RULE))
    return {"answer": answer, "trace": _log(state, "generate", t0, context_ids=state.get("relevant_ids", []))}


class AnswerGrade(BaseModel):
    grounded: bool
    answers_question: bool
    reason: str


def grade_answer(state):
    t0 = time.perf_counter()
    g = structured(AnswerGrade).invoke(prompts.GRADE_ANSWER.format(
        context=_context(state) or "(empty)", question=_interpreted(state), answer=state["answer"]))
    grade = {**state.get("grade", {}), **g.model_dump()}
    return {"grade": grade, "trace": _log(state, "grade_answer", t0, **g.model_dump())}


# ---------------------------------------------------------------- slots + HITL clarification
class CoursePick(BaseModel):
    codes: list[str]


def resolve_slots(state):
    t0 = time.perf_counter()
    q, profile = state["question"], dict(state.get("profile") or {})
    if not profile.get("program"):
        profile["program"] = prq.resolve_program(q)
    targets = state.get("target_courses") or prq.resolve_courses(q)
    if not targets and state["intent"] == "eligibility":
        catalog = "\n".join(f"{c['code']}: {c['name_en']} / {c['name_ar']}" for c in prq.courses().values())
        picked = structured(CoursePick).invoke(prompts.COURSE_PICK.format(catalog=catalog, question=q)).codes
        targets = [c.upper() for c in picked if c.upper() in prq.courses()]
    missing = []
    if not profile.get("program"):
        missing.append("program")
    if state["intent"] == "eligibility":
        if not targets:
            missing.append("course")
        if profile.get("completed_courses") is None:
            missing.append("completed_courses")
    if state.get("clarifications", 0) >= 2:  # don't nag forever: proceed with what we have
        missing = [m for m in missing if m == "course"]
    return {"profile": profile, "target_courses": targets, "missing_slots": missing,
            "trace": _log(state, "resolve_slots", t0, program=profile.get("program"), courses=targets, missing=missing)}


_SLOT_TEXT = {
    "program": f"Which program are you in ({' / '.join(prq.programs())})? — إنت في أنهي برنامج؟",
    "course": "Which course do you mean? — تقصد أنهي مادة؟",
    "completed_courses": "Which courses have you passed (course names, comma-separated)? — نجحت في أنهي مواد؟",
}


def clarify(state):
    """HITL #1: pause the graph and ask the user for missing information."""
    t0 = time.perf_counter()
    missing = state["missing_slots"]
    reply = interrupt({"type": "clarification", "missing": missing,
                       "question": "\n".join(_SLOT_TEXT[m] for m in missing)})
    profile = dict(state.get("profile") or {})
    targets = list(state.get("target_courses") or [])
    if isinstance(reply, dict):  # structured form from the UI
        if reply.get("program"):
            profile["program"] = reply["program"]
        if reply.get("completed_courses") is not None:
            profile["completed_courses"] = [c.upper() for c in reply["completed_courses"]]
        if reply.get("course"):
            targets = [reply["course"].upper()]
    else:  # free text (CLI / chat): "AI, passed CS101 CS102 MTH101"
        text = str(reply)
        profile["program"] = profile.get("program") or prq.resolve_program(text) or prq.resolve_program(text.upper())
        codes = prq.resolve_courses(text)
        if "course" in missing and codes:
            targets, codes = codes[:1], codes[1:]
        if "completed_courses" in missing:
            profile["completed_courses"] = codes
    return {"profile": profile, "target_courses": targets, "clarifications": state.get("clarifications", 0) + 1,
            "trace": _log(state, "clarify", t0, asked=missing, reply=reply)}


# ---------------------------------------------------------------- tool branch
def check_prerequisites(state):
    t0 = time.perf_counter()
    p = state["profile"]
    results = [prq.check_prerequisites.invoke({
        "course": c, "program": p.get("program"), "completed_courses": p.get("completed_courses") or [],
        "completed_hours": p.get("completed_hours")}) for c in state["target_courses"]]
    return {"tool_result": {"results": results},
            "trace": _log(state, "check_prerequisites", t0, results=[(r["course"], r["eligible"]) for r in results])}


def explain_eligibility(state):
    t0 = time.perf_counter()
    answer = _ask(prompts.ELIGIBILITY_ANSWER.format(
        result=json.dumps(state["tool_result"], ensure_ascii=False), program=state["profile"].get("program"),
        question=state["question"], language_rule=prompts.LANGUAGE_RULE))
    if any(not r["eligible"] for r in state["tool_result"]["results"]):
        answer += "\n\n💡 I can draft an e-mail to your academic advisor to request a prerequisite waiver (Article 19)."
    return {"answer": answer, "trace": _log(state, "explain_eligibility", t0)}


# ---------------------------------------------------------------- e-mail branch + HITL approval
def draft_email(state):
    t0 = time.perf_counter()
    facts = "\n".join(m.content[:600] for m in state["messages"][-5:-1] if isinstance(m, AIMessage))
    prompt = prompts.EMAIL.format(program=state["profile"].get("program"),
                                  completed=", ".join(map(prq.name, state["profile"].get("completed_courses") or [])) or "unknown",
                                  facts=facts or "none", question=state["question"])
    if state.get("email_feedback"):
        prompt += f"\n\nRevise the previous draft according to this feedback: {state['email_feedback']}\nPrevious draft:\n{state['email_draft']}"
    return {"email_draft": _ask(prompt), "trace": _log(state, "draft_email", t0, revision=bool(state.get("email_feedback")))}


def human_review(state):
    """HITL #2: sensitive action — nothing leaves the system without explicit approval."""
    t0 = time.perf_counter()
    decision = interrupt({"type": "approval", "draft": state["email_draft"],
                          "question": "Approve sending this e-mail to your advisor? — توافق على إرسال الإيميل ده؟"})
    if isinstance(decision, str):
        decision = {"action": decision}
    action = decision.get("action", "reject")
    update = {"email_status": action, "email_feedback": decision.get("feedback", "")}
    if decision.get("draft"):  # user edited the text before approving
        update["email_draft"] = decision["draft"]
    update["trace"] = _log(state, "human_review", t0, action=action)
    return update


def send_email(state):
    """Simulated delivery: the approved e-mail is written to the outbox folder."""
    t0 = time.perf_counter()
    settings.outbox_dir.mkdir(parents=True, exist_ok=True)
    path = settings.outbox_dir / f"advisor_email_{datetime.now():%Y%m%d_%H%M%S}.txt"
    path.write_text(state["email_draft"], encoding="utf-8")
    answer = f"✅ Approved. The e-mail was saved to the outbox (simulated send): `{path.name}`\n\n---\n{state['email_draft']}"
    return {"answer": answer, "trace": _log(state, "send_email", t0, file=path.name)}


def email_cancelled(state):
    return {"answer": "❌ E-mail cancelled — nothing was sent. / تم إلغاء الإيميل ومحدش اتبعتله حاجة.",
            "trace": _log(state, "email_cancelled", time.perf_counter())}


# ---------------------------------------------------------------- direct branches
def direct_answer(state):
    t0 = time.perf_counter()
    history = [(("user" if isinstance(m, HumanMessage) else "assistant"), m.content) for m in state["messages"][-6:]]
    answer = text_of(get_llm().invoke([("system", prompts.GENERAL.format(language_rule=prompts.LANGUAGE_RULE)), *history]))
    return {"answer": answer, "trace": _log(state, "direct_answer", t0)}


def out_of_scope(state):
    return {"answer": prompts.OUT_OF_SCOPE, "trace": _log(state, "out_of_scope", time.perf_counter())}


def finalize(state):
    answer = state.get("answer") or "Sorry, I could not produce an answer."
    g = state.get("grade") or {}
    if state.get("intent") == "regulation" and g and not (g.get("grounded") and g.get("answers_question")):
        answer += ("\n\n⚠️ Low confidence: the evaluator could not fully verify this answer against the bylaw "
                   "after the maximum number of retries. Please confirm with your academic advisor.")
    return {"answer": answer, "messages": [AIMessage(answer)],
            "trace": _log(state, "finalize", time.perf_counter(), retries=state.get("retries", 0))}
