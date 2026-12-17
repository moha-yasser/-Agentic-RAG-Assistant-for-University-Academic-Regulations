"""Graph state schema shared by every node."""
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Intent = Literal["regulation", "eligibility", "advisor_email", "general", "out_of_scope"]
INTENTS: list[str] = ["regulation", "eligibility", "advisor_email", "general", "out_of_scope"]


class StudentProfile(TypedDict, total=False):
    program: str | None          # CS / AI / IS
    completed_courses: list[str]  # passed course codes
    completed_hours: int | None
    cgpa: float | None


class AgentState(TypedDict, total=False):
    # conversation (persisted across turns by the checkpointer)
    messages: Annotated[list[AnyMessage], add_messages]
    profile: StudentProfile

    # per-turn fields (reset by the `start` node)
    question: str                 # latest user question
    search_query: str             # current (possibly rewritten) retrieval query
    intent: Intent
    route_source: str             # "lora" | "llm" | "lora-low-conf->llm"
    route_confidence: float
    complexity: Literal["simple", "complex"]
    documents: list[dict]         # retrieved chunks {doc_id, title, content, score}
    relevant_ids: list[str]       # chunks the evaluator kept
    retries: int                  # self-correction counter
    grade: dict                   # last evaluator verdict
    target_courses: list[str]
    missing_slots: list[str]      # info the user must provide (HITL clarification)
    clarifications: int
    tool_result: dict
    email_draft: str
    email_feedback: str
    email_status: str             # approved | rejected
    answer: str
    # per-turn log of node decisions, rendered by the UI ("refinement steps")
    trace: list[dict]
