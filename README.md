# 🎓 Academic Regulations Assistant — Agentic RAG with LangChain & LangGraph

An agentic Retrieval-Augmented Generation system that answers students' questions about a
faculty's **undergraduate bylaw, course catalog, prerequisites and graduation requirements**,
in **Arabic, English, or code-switched Egyptian Arabic / Franco**.

Instead of a single retrieve-then-generate pass, a **LangGraph state machine**:

* **routes** each question by intent (hybrid **LoRA classifier + LLM fallback**, PEFT bonus),
  complexity and data source;
* **self-corrects**: an evaluator grades retrieved chunks and the generated answer, rewrites the
  query and re-retrieves, bounded by a retry counter;
* computes **eligibility** with a deterministic prerequisite **tool** (no hallucinated rules);
* **pauses for a human** (LangGraph `interrupt` + SQLite checkpointing) to ask for missing
  information, and to approve any e-mail before it is "sent" to the academic advisor.

The LLM runs locally in **LM Studio** (default: Qwen 3.5 9B) through its OpenAI-compatible API.

> Data: `data/university/` holds the **real course catalog of the AI program** (College of Computing and IT, Cairo:
> 112 courses with prerequisites, cleaned by `clean_courses.py`, no student grades or names). The **bylaw text is still a
> synthetic sample** and must be replaced with the real one (see [data/university/README.md](data/university/README.md)).

---

## Architecture

```mermaid
flowchart TD
    S([START]) --> start[start<br/>reset per-turn state] --> classify{{"classify<br/>LoRA router → LLM fallback<br/>+ complexity"}}

    classify -- regulation --> retrieve[retrieve<br/>Chroma · multilingual-e5]
    classify -- eligibility --> slots[resolve_slots<br/>program · course · passed courses]
    classify -- advisor_email --> slots
    classify -- general --> direct[direct_answer]
    classify -- out_of_scope --> oos[out_of_scope]

    retrieve --> gdocs{{grade_documents<br/>evaluator}}
    gdocs -- relevant --> gen[generate<br/>cited answer]
    gdocs -- none relevant & retries left --> rewrite[rewrite_query<br/>retries += 1]
    rewrite --> retrieve
    gen --> gans{{grade_answer<br/>grounded? answers?}}
    gans -- yes / retries exhausted --> fin
    gans -- no & retries left --> rewrite

    slots -- info missing --> clarify[/"⏸ clarify<br/>HITL interrupt"/]
    clarify --> slots
    slots -- eligibility --> tool[check_prerequisites<br/>deterministic tool]
    tool --> explain[explain_eligibility] --> fin
    slots -- email --> draft[draft_email]
    draft --> review[/"⏸ human_review<br/>HITL approve · revise · reject"/]
    review -- revise --> draft
    review -- approve --> send[send_email<br/>outbox, simulated] --> fin
    review -- reject --> cancel[email_cancelled] --> fin

    direct --> fin
    oos --> fin
    fin[finalize<br/>low-confidence caveat] --> E([END])
```

The diagram above is hand-annotated. The diagram LangGraph generates from the compiled graph is
[docs/graph.png](docs/graph.png) (`python docs/export_graph.py`; if mermaid.ink is unreachable,
open `docs/graph.html` in a browser).

### State schema (`src/arag/graph/state.py`)

| Field | Purpose |
|---|---|
| `messages` | Conversation history (`add_messages` reducer), persisted per `thread_id` |
| `profile` | Student program, passed courses, completed hours (filled from UI or by HITL) |
| `question`, `search_query` | Original question and current (possibly rewritten) retrieval query |
| `intent`, `route_source`, `route_confidence`, `complexity` | Routing decision and who made it |
| `documents`, `relevant_ids` | Retrieved chunks and the subset the evaluator kept |
| `retries`, `grade` | Self-correction counter and last evaluator verdict |
| `missing_slots`, `clarifications` | What to ask the human, and how many times we asked |
| `target_courses`, `tool_result` | Eligibility tool input/output |
| `email_draft`, `email_feedback`, `email_status` | E-mail HITL loop |
| `answer`, `trace` | Final answer and the per-turn step log shown in the UI |

### Design rationale (short)

* **Article-level chunking** — bylaw articles are short, self-contained legal units; one chunk per
  article gives precise citations (`[art-11]`) and avoids splitting a rule from its exception.
* **Eligibility is computed, not generated** — prerequisite checks are a graph traversal over
  structured data; the LLM only explains the verdict.
* **Two evaluator gates** — retrieval relevance (cheap, catches bad recall) and answer groundedness
  (catches hallucination); both feed the same bounded rewrite loop.
* **Hybrid router** — a 0.3%-parameter LoRA adapter on XLM-R handles code-switched text in ~10 ms;
  the LLM is called only when the classifier's confidence is below a threshold.
* **HITL with persistent checkpoints** — `SqliteSaver` lets a paused conversation survive a
  restart; nothing leaves the system without explicit approval.

---

## Project structure

```
├── data/
│   ├── university/        # real AI-program catalog (raw CSV → clean_courses.py → courses.json) + sample bylaw
│   ├── sample/            # original fully synthetic dataset (kept for reference)
│   └── intent/            # intent dataset builder + hand-written test set (LoRA)
├── src/arag/
│   ├── config.py          # settings from .env
│   ├── llm.py             # LM Studio chat model + multilingual embeddings
│   ├── text.py            # Arabic normalization, course-code parsing
│   ├── ingestion/ingest.py# load → clean → chunk → embed → Chroma
│   ├── retrieval.py       # vector search
│   ├── prompts.py         # every prompt template
│   ├── router/            # LoRA training + hybrid intent router
│   ├── tools/prerequisites.py  # deterministic eligibility tool
│   ├── graph/             # state.py · nodes.py · edges.py · builder.py
│   ├── agent.py           # streaming / resume API used by UI, CLI and eval
│   ├── cli.py             # terminal chat
│   └── ui/app.py          # Streamlit UI
├── eval/                  # eval_set.jsonl, run_eval.py, eval_router.py, results/
├── tests/                 # unit tests (no LLM needed)
└── docs/                  # report draft, diagrams, screenshots
```

---

## Setup

Requirements: Python 3.10+, [LM Studio](https://lmstudio.ai) with a chat model downloaded.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or the CPU wheel
pip install -r requirements.txt
pip install -e .
copy .env.example .env                 # then edit LLM_MODEL etc. if needed
```

Start the LM Studio server and load the model (GUI → Developer → Start server, or CLI):

```powershell
lms server start
lms load qwen/qwen3.5-9b --context-length 8192 --gpu max
```

Build the vector store, train the router (optional, ~3 min on a laptop GPU), run:

```powershell
python -m arag.ingestion.ingest --rebuild
python data/intent/build_dataset.py
python -m arag.router.train_lora
streamlit run src/arag/ui/app.py
```

Without a trained adapter the router silently falls back to the LLM.
Terminal alternative: `python -m arag.cli --program AI`.

---

## Sample queries (one per branch)

| Branch | Example | What you should see |
|---|---|---|
| Regulation → RAG | `What happens if my CGPA is below 2.0?` | retrieve → grade_documents → generate → grade_answer, citations `[art-8]` |
| Regulation (Arabic) | `لو غبت أكتر من 25% من المحاضرات إيه اللي هيحصل؟` | same path, answer in Arabic citing `[art-5]` |
| Self-correction | `lw fatny el final b 3ozr, a3mel eh?` (Franco) | if the first retrieval is weak: **rewrite_query** (retry 1) → re-retrieve |
| Eligibility → tool | `Can I register Deep Learning?` with program AI and passed courses set | check_prerequisites → missing CAI3101 + study path |
| HITL clarification | `ينفع أسجل CAI4201؟` with an empty profile | ⏸ asks "which program / which courses did you pass?", then resumes |
| HITL approval | `Draft an email to my advisor requesting a prerequisite waiver for CAI3103` | ⏸ shows the draft; Approve / Revise / Reject |
| General | `Hi! what can you help me with?` | direct_answer |
| Out of scope | `What's the price of bitcoin today?` | polite bilingual refusal |

---

## Evaluation

```powershell
pytest                                      # unit tests: tool, edges, ingestion
python eval/eval_router.py                  # LoRA vs LLM vs hybrid router on held-out test set
python eval/run_eval.py --tag full          # full graph, max 2 retries
python eval/run_eval.py --tag no_selfcorr --max-retries 0   # ablation: no self-correction
```

Outputs land in `eval/results/`: per-question CSV, `*_summary.json` (routing accuracy,
Hit@k / Recall@k / MRR before vs after self-correction, context precision, faithfulness,
groundedness, citation validity, answer correctness, eligibility accuracy, HITL trigger rate,
latency per route) and a latency-per-route chart.

---

## Team & contributions

The course requires every member to commit their own work. Suggested ownership split:

| Member | Area | Main files |
|---|---|---|
| Member 1 | Data collection & ingestion | `data/`, `src/arag/ingestion/`, `src/arag/text.py` |
| Member 2 | Graph, routing, self-correction | `src/arag/graph/`, `src/arag/prompts.py`, `src/arag/retrieval.py` |
| Member 3 | Tools, HITL, UI | `src/arag/tools/`, `src/arag/agent.py`, `src/arag/ui/`, `src/arag/cli.py` |
| Member 4 | PEFT router & evaluation | `src/arag/router/`, `data/intent/`, `eval/`, `tests/` |

See [docs/report.md](docs/report.md) for the technical report draft.
