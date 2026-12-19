"""Streamlit UI: chat + live reasoning path (routing, self-correction) + HITL pause/resume.

Run:  streamlit run src/arag/ui/app.py
"""
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from arag.agent import config_for, pending_interrupt, stream_turn  # noqa: E402
from arag.config import ROOT, settings  # noqa: E402
from arag.graph.builder import build_graph  # noqa: E402
from arag.tools.prerequisites import courses, name, programs  # noqa: E402

st.set_page_config(page_title="Academic Regulations Assistant", page_icon="🎓", layout="wide")
# each paragraph takes its direction from its first letter: Arabic renders RTL, English LTR
st.markdown("<style>[data-testid='stChatMessage'] p, [data-testid='stChatMessage'] li"
            "{unicode-bidi: plaintext; text-align: start;} textarea{unicode-bidi: plaintext;}</style>",
            unsafe_allow_html=True)

ICON = {"start": "📝", "classify": "🧭", "retrieve": "📚", "grade_documents": "⚖️", "rewrite_query": "🔁",
        "generate": "✍️", "grade_answer": "🔍", "resolve_slots": "🧩", "clarify": "⏸️", "check_prerequisites": "🛠️",
        "explain_eligibility": "💬", "draft_email": "📧", "human_review": "⏸️", "send_email": "📤",
        "email_cancelled": "🚫", "direct_answer": "💬", "out_of_scope": "🚧", "finalize": "✅"}


@st.cache_resource(show_spinner="Loading models (first start only)…")
def graph():
    from arag.retrieval import search
    from arag.router.intent_router import lora_router

    lora_router()          # load the LoRA classifier now, not on the first question
    search("warm-up", 1)   # load the embedding model + vector store
    return build_graph()


def describe(step: dict) -> str:
    n, ms = step["node"], step.get("ms", 0)
    head = f"{ICON.get(n, '•')} **{n}** · {ms} ms"
    if n == "classify":
        return f"{head} → intent **`{step['intent']}`** via `{step['source']}` (conf {step['confidence']}), complexity `{step['complexity']}`"
    if n == "retrieve":
        hits = ", ".join(f"`{i}` {s:.2f}" for i, s in step["hits"])
        return f"{head} · query: _{step['query']}_ · top-{step['k']}: {hits}"
    if n == "grade_documents":
        return f"{head} · kept {step['kept'] or '∅'} · dropped {step['dropped'] or '∅'}"
    if n == "rewrite_query":
        return f"{head} · **retry {step['retry']}** → _{step['new_query']}_"
    if n == "grade_answer":
        ok = "✅" if step["grounded"] and step["answers_question"] else "❌"
        return f"{head} · {ok} grounded={step['grounded']}, answers={step['answers_question']} — {step['reason']}"
    if n == "resolve_slots":
        return f"{head} · program={step['program']}, courses={step['courses']}, missing={step['missing'] or '∅'}"
    if n == "clarify":
        return f"{head} · asked {step['asked']} → user replied {step['reply']}"
    if n == "check_prerequisites":
        return f"{head} · " + ", ".join(f"{c}: {'eligible' if ok else 'NOT eligible'}" for c, ok in step["results"])
    if n == "human_review":
        return f"{head} · human decision: **{step['action']}**"
    if n == "send_email":
        return f"{head} · saved `{step['file']}`"
    if n == "finalize":
        return f"{head} · retries used: {step.get('retries', 0)}"
    return head


# ------------------------------------------------------------------ session
ss = st.session_state
ss.setdefault("thread", str(uuid.uuid4()))
ss.setdefault("chat", [])        # [{"role", "content", "steps"}]
ss.setdefault("steps", [])       # steps of the turn in progress (survive HITL pauses)

with st.sidebar:
    st.header("🎓 Student profile")
    program = st.selectbox("Program", ["(not set)", *programs()])
    share = st.toggle("Share my passed courses", value=False,
                      help="If off, the assistant will pause and ask when it needs them (HITL).")
    passed = st.multiselect("Passed courses", sorted(courses(), key=name), format_func=name, disabled=not share)
    hours = st.number_input("Completed credit hours (optional)", 0, 160, 0, disabled=not share)
    st.header("⚙️ Agent")
    router_mode = st.radio("Intent router", ["auto", "lora", "llm"], horizontal=True,
                           help="auto = LoRA classifier, LLM fallback when unsure")
    max_retries = st.slider("Max self-correction retries", 0, 3, settings.max_retries)
    if st.button("🆕 New conversation", use_container_width=True):
        ss.thread, ss.chat, ss.steps = str(uuid.uuid4()), [], []
        st.rerun()
    st.caption(f"LLM: `{settings.llm_model}` @ {settings.llm_base_url}")
    st.caption(f"Thread: `{ss.thread[:8]}`")
    png = ROOT / "docs" / "graph.png"
    if png.exists():
        with st.expander("LangGraph workflow"):
            st.image(str(png))

st.title("Academic Regulations Assistant · مساعد لوائح الكلية")
st.caption("Agentic RAG (LangChain + LangGraph) · AI-program course catalog · sample bylaw text · Arabic / English")

for m in ss.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("steps"):
            with st.expander(f"🔎 Reasoning path ({len(m['steps'])} steps)"):
                for s in m["steps"]:
                    st.markdown(describe(s))

overrides = {"router_mode": router_mode, "max_retries": max_retries}


def run(events):
    """Consume streamed graph events, showing each node live; handle finish or pause."""
    with st.status("Running agent…", expanded=True) as status:
        for s in ss.steps:
            st.markdown(describe(s))
        for node, update in events:
            if node == "__interrupt__":
                status.update(label="⏸️ Waiting for you (human-in-the-loop)", state="error", expanded=True)
                st.rerun()
            new = (update.get("trace") or [])[-1:]
            for s in new:
                ss.steps.append(s)
                st.markdown(describe(s))
            if node == "finalize":
                ss.chat.append({"role": "assistant", "content": update["answer"], "steps": ss.steps})
                ss.steps = []
        status.update(label="Done", state="complete")
    st.rerun()


pause = pending_interrupt(graph(), ss.thread)
if pause:
    with st.chat_message("assistant"):
        with st.expander("🔎 Steps so far", expanded=False):
            for s in ss.steps:
                st.markdown(describe(s))
        if pause["type"] == "clarification":
            st.warning("⏸️ **Paused — I need more information**\n\n" + pause["question"].replace("\n", "  \n"))
            with st.form("clarify"):
                reply = {}
                if "program" in pause["missing"]:
                    reply["program"] = st.selectbox("Program / البرنامج", list(programs()))
                if "course" in pause["missing"]:
                    reply["course"] = st.selectbox("Course / المادة", sorted(courses(), key=name), format_func=name)
                if "completed_courses" in pause["missing"]:
                    reply["completed_courses"] = st.multiselect("Passed courses / المواد اللي نجحت فيها", sorted(courses(), key=name), format_func=name)
                if st.form_submit_button("▶️ Resume"):
                    run(stream_turn(graph(), ss.thread, resume=reply, **overrides))
        else:
            st.warning("⏸️ **Paused — approval required before sending an e-mail to your advisor**")
            draft = st.text_area("Draft (you can edit it)", pause["draft"], height=260)
            feedback = st.text_input("Feedback for a revision (optional)")
            c1, c2, c3 = st.columns(3)
            if c1.button("✅ Approve & send", type="primary", use_container_width=True):
                run(stream_turn(graph(), ss.thread, resume={"action": "approve", "draft": draft}, **overrides))
            if c2.button("✏️ Revise", use_container_width=True, disabled=not feedback):
                run(stream_turn(graph(), ss.thread, resume={"action": "revise", "feedback": feedback}, **overrides))
            if c3.button("🚫 Reject", use_container_width=True):
                run(stream_turn(graph(), ss.thread, resume={"action": "reject"}, **overrides))

if prompt := st.chat_input("Ask about the bylaw, a course, or your eligibility… اسأل عن اللائحة أو المواد", disabled=bool(pause)):
    stored = graph().get_state(config_for(ss.thread)).values.get("profile") or {}
    profile = dict(stored)
    if program != "(not set)":
        profile["program"] = program
    if share:
        profile["completed_courses"] = passed
        profile["completed_hours"] = hours or None
    ss.chat.append({"role": "user", "content": prompt})
    ss.steps = []
    with st.chat_message("user"):
        st.markdown(prompt)
    run(stream_turn(graph(), ss.thread, prompt, profile=profile, **overrides))
