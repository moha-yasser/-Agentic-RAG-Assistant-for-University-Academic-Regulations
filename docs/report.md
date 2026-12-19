# Technical Report — Agentic RAG Assistant for University Academic Regulations

> Evaluation numbers marked **(measured)** come from `eval/results/` (run on 12 Dec 2026) on the real AI-program
> course catalog (112 courses) with the synthetic sample bylaw text.

---

## 1. Title Page & Team Contribution Matrix

**Project:** Academic Regulations Assistant — Agentic RAG with LangChain & LangGraph  
**Course:** ________________ · **Instructor:** ________________ · **Date:** 13 December 2026  
**Repository:** ________________

| Member | GitHub | Technical contributions | Commits / PRs |
|---|---|---|---|
| ________ | ________ | Data collection & cleaning, ingestion pipeline, Arabic normalization | ____ |
| ________ | ________ | LangGraph state/nodes/edges, routing, self-correction loop, prompts | ____ |
| ________ | ________ | Prerequisite tool, HITL (interrupts + checkpointing), Streamlit UI, CLI | ____ |
| ________ | ________ | LoRA intent router (PEFT), evaluation framework, tests, report | ____ |

---

## 2. Problem Definition & Domain Motivation

**Problem.** Students repeatedly ask advisors the same questions: *How many hours can I register?
What happens if my GPA drops below 2.0? Can I take Deep Learning next term?* The answers are
spread over a long bylaw, a course catalog and prerequisite tables, and students ask in Egyptian
Arabic, English and code-switched "Franco" text.

**Target users.** Undergraduate students (primary), academic advisors (reduced load), and
student-affairs staff.

**Why single-pass RAG is inadequate.**
1. *Heterogeneous questions*: "what does the rule say" needs retrieval, but "can **I** register X"
   is a computation over the student's record and the prerequisite graph — an LLM that only reads
   retrieved text will guess (and hallucinated prerequisites are harmful).
2. *Vocabulary mismatch*: students say "اتحرمت من الامتحان" / "fatny el final", the bylaw says
   "denied entry to the final exam". A single retrieval pass silently fails.
3. *Missing context*: eligibility depends on the program and passed courses that are often not
   in the question.
4. *Sensitive actions*: sending a petition/e-mail to an advisor must not happen without consent.

**How agentic orchestration solves it.** A LangGraph state machine routes each request to the
right data source (vector store, deterministic tool, or the LLM alone), verifies its own
retrieval and answers in a bounded feedback loop, and pauses for the human when information is
missing or an action is sensitive.

---

## 3. System Architecture & LangGraph Workflow

### 3.1 Workflow diagram
![LangGraph workflow, generated from the compiled graph](graph.png)

### 3.2 State schema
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

`messages` uses the `add_messages` reducer and is
persisted per `thread_id` by the checkpointer; every other field is reset by the `start` node at
the beginning of each turn, so a new question never inherits a stale retry counter or documents.

### 3.3 Nodes
| Node | Type | Responsibility |
|---|---|---|
| `classify` | router | LoRA classifier → LLM fallback; complexity heuristic (k = 4 or 7) |
| `retrieve` | retrieval | Chroma similarity search with multilingual-e5 embeddings |
| `grade_documents` | evaluator | LLM grades every chunk; keeps relevant ids (hallucinated ids dropped) |
| `rewrite_query` | corrector | Rewrites the query in formal bilingual bylaw terms; `retries += 1` |
| `generate` | generator | Answers only from kept chunks with `[id]` citations |
| `grade_answer` | evaluator | Groundedness + answers-the-question verdict |
| `resolve_slots` | extractor | Program/course from text (regex + Arabic-normalized name match, LLM fallback) |
| `clarify` | **HITL** | `interrupt()` asking for missing program / course / passed courses |
| `check_prerequisites` | tool | Deterministic eligibility check + topologically ordered study path |
| `draft_email` / `human_review` | **HITL** | Draft → `interrupt()` → approve / revise (loop) / reject |
| `send_email` | action | Simulated send (writes to `storage/outbox/`) only after approval |
| `direct_answer`, `out_of_scope`, `finalize` | — | General chat, refusal, final message + low-confidence caveat |

### 3.4 Conditional edges and loops
* `route_by_intent` — 5-way branch after `classify`.
* `after_doc_grading` — relevant → generate; otherwise rewrite while `retries < MAX_RETRIES`.
* `after_answer_grading` — grounded & answering → finalize; otherwise rewrite (same counter).
* `after_slots` — missing info → `clarify` (max 2 times), else tool or e-mail branch.
* `after_review` — approve / revise / reject.
Both loops are bounded: the retry counter is shared by the two evaluator gates, so the worst case is
`1 + MAX_RETRIES` retrievals per question.

### 3.5 HITL interrupt points and checkpointing
`interrupt()` serializes the pending question into the checkpoint (SQLite, `SqliteSaver`) and
returns control to the UI. The UI resumes with `Command(resume=...)` on the same `thread_id`;
the interrupted node re-runs and receives the human's answer. Because checkpoints are on disk,
a paused conversation survives an application restart.

### 3.6 Design rationale
* **Article-level chunking.** Bylaw articles are short, self-contained legal units; one chunk per article
  gives precise citations (`[art-11]`) and never splits a rule from its exception. *Alternative considered:*
  fixed-size chunks with overlap, rejected because they cut rules mid-sentence and blur citations.
* **Eligibility is computed, not generated.** A prerequisite check is a graph traversal over structured data;
  the LLM only explains the verdict. *Alternative:* LLM tool-calling over retrieved catalog text, rejected
  because the 9B model invented prerequisites.
* **Two evaluator gates.** Retrieval relevance (cheap, catches bad recall) and answer groundedness (catches
  hallucination) feed the same bounded rewrite loop. *Alternative:* a single combined grader, which could not
  tell *why* an answer failed.
* **Hybrid router.** A 0.3 %-parameter LoRA adapter on XLM-R handles code-switched text in milliseconds; the
  LLM is called only when the classifier is unsure.
* **HITL with persistent checkpoints.** `SqliteSaver` lets a paused conversation survive a restart; nothing
  leaves the system without explicit approval.
* **Courses by name, not by code.** Students remember course *names*, not catalog codes, so every place a
  student enters or reads a course uses the name (see 3.8). Codes stay as internal keys only.

### 3.7 PEFT bonus — LoRA intent router
* Base: `xlm-roberta-base` (278 M params, 100 languages incl. Arabic).
* LoRA r = 8, α = 16, dropout 0.1 on attention `query`/`value`; classifier head trained.
* Trainable parameters: **889 K / 279 M = 0.32 %** (measured) — adapter file 3.4 MB; training 22 s on an RTX 4060 (15 epochs, best val macro-F1 0.916).
* Data: template-generated AR/EN/Franco set (346 unique examples, 85/15 train/val split), class-weighted loss for imbalance;
  evaluated on a **separately hand-written** test set (37 queries) to avoid template leakage.
* Hybrid policy: if softmax confidence < 0.80 the LLM decides.

### 3.8 Course names instead of codes
Students do not memorize codes such as `CAI3101`; they know "Introduction to Artificial Intelligence /
مقدمة في الذكاء الاصطناعي". The system therefore works with names at every touch point:

* **Input.** The "Passed courses" list in the sidebar and the course pickers in the clarification form show
  each course as *English name / Arabic name*, sorted by name. Codes are kept only as hidden values.
  Typed text also works: `resolve_courses()` matches English or Arabic names (Arabic-normalized,
  longest name first, so "Advanced Databases" wins over "Databases").
* **Output.** The prerequisite tool returns `missing_prerequisite_names` and `study_path_names` next to
  the codes, its reasons use names, and the answer prompt instructs the model to refer to courses by
  name (Arabic name in Arabic answers, English name in English answers).
* **Check.** A unit test asserts that the tool's reasons contain names and no codes. Example answer to
  "ينفع اسجل التعلم العميق؟": *you cannot register Deep Learning yet; first take Discrete Structures,
  Object-oriented Programming, Data Structures and Algorithms, then Introduction to Artificial Intelligence*,
  with no course code in the reply.

---

## 4. Technical Challenges and Solutions

| # | Challenge | Solution |
|---|---|---|
| 1 | Qwen 3.5 "thinking" mode made every LLM call 5–10 s (≈170 reasoning tokens for a one-word answer) | `reasoning_effort="none"` through LM Studio's OpenAI API (measured: 8.0 s → 0.5 s); configurable via `.env` |
| 2 | Unreliable JSON from a 9B model for graders/routers | LM Studio JSON-schema constrained decoding (`with_structured_output(method="json_schema")`) with Pydantic schemas |
| 3 | Arabic/English/Franco retrieval with an English-centric embedder (nomic) | Switched to `multilingual-e5-base` with `query:`/`passage:` prefixes; bilingual article text; bilingual query rewrite |
| 4 | Arabic spelling variants (أ/ا/إ, ة/ه, ى/ي, tatweel, diacritics) broke course-name matching | `normalize_ar()` used for matching only (display text untouched) |
| 5 | "is" (English word) matched the IS program | Program codes matched only as standalone upper-case tokens; aliases > 3 chars |
| 6 | LLM hallucinated prerequisites | Eligibility moved to a deterministic tool; LLM only phrases the verdict |
| 7 | Grader returned chunk ids that were never retrieved | Intersect with retrieved ids, keep rank order |
| 8 | Infinite clarification / retry loops | Bounded counters (`MAX_RETRIES`, 2 clarifications), then finalize with an explicit low-confidence caveat |
| 9 | Interrupted runs lost on app restart; Streamlit reruns the script on every click | SQLite checkpointer keyed by `thread_id`; UI rebuilds the pause form from `graph.get_state()` |
| 10 | Template-generated intent data inflates accuracy | Hand-written held-out test set with different phrasing |
| 11 | Franco questions ("kam mara a2dar a3eed madda?") were routed to *general*, and the document grader accepted off-topic chunks (postponement instead of course repetition) — the answer was wrong yet "grounded" | Router few-shot Franco examples; grader must first write an English `interpretation` of the question, then judge *direct* relevance; the interpretation is reused by `generate`, `grade_answer` and `rewrite_query` |
| 12 | The real course list is a student's transcript PDF: two-column layout, truncated titles ("decision maki"), abbreviations ("op. sys."), typos ("for al"), stray characters ("EBA1204\|"), plus personal data | Transcribed only catalog columns to `raw_course_list.csv` (no grades, terms, GPA, name or ID); `clean_courses.py` normalizes titles, validates that every prerequisite code exists, adds Arabic names and levels |
| 13 | Rewritten queries copied the whole topic list from the prompt and drifted off-topic | Rewrite prompt limited to the same rule, ≤ 15 words, bilingual, conditioned on the interpretation |
| 14 | Users do not remember course codes, so selecting passed courses by code and reading codes in answers was unusable | Pickers show English/Arabic names; tool output and prompts use names; codes stay internal (Section 3.8) |
| 15 | Two 9B models loaded at once in LM Studio overflowed the 8 GB GPU (replies took ~58 s) | Load only the model named in `.env`; a reply now takes 1–3 s |

---

## 5. Experimental Evaluation & Case Studies

### 5.1 Setup
Hardware: laptop with RTX 4060 Laptop GPU (8 GB VRAM), 15.3 GB RAM · LLM: Qwen 3.5 9B (LM Studio, 8 k context, thinking off) ·
Embeddings: multilingual-e5-base · Vector store: Chroma (cosine) · Eval set: 37 questions
(18 regulation + 5 hard dialect/Franco regulation, 6 eligibility incl. 1 clarification, 2 e-mail,
3 general, 3 out-of-scope), Arabic / English / Franco. LLM-as-judge = same local model (see limitations).

### 5.2 Routing (held-out hand-written test set, 37 queries) — measured
| Router | Accuracy | Macro-F1 | Mean latency | LLM calls |
|---|---|---|---|---|
| LLM only (Qwen 3.5 9B) | 1.000 | 1.000 | 1596 ms | 100 % |
| LoRA only (XLM-R + LoRA r=8) | 0.865 | 0.825 | 28–215 ms* | 0 % |
| **Hybrid (LoRA, LLM if conf < 0.80)** | 0.973 | 0.971 | 774 ms | **22 %** |

\*28 ms measured alone after training; ~215 ms when the GPU is shared with LM Studio.
The hybrid comes within one query of the LLM while calling it for only ~1 in 5 questions
(2× faster on average). LoRA alone is weakest on regulation vs. eligibility (both mention courses).

### 5.3 Retrieval relevance (23 regulation questions, gold ids) — measured
Index: 137 chunks (24 bylaw articles + 112 real courses + 1 program). The 112 course chunks compete
with the bylaw articles, so first-pass retrieval is harder than with the small synthetic catalog.

| Run | Hit@k first | Hit@k final | Recall first | Recall final | MRR final | Context precision |
|---|---|---|---|---|---|---|
| No self-correction (`MAX_RETRIES=0`) | 0.783 | 0.783 | 0.717 | 0.717 | 0.732 | 0.783 |
| **Full (`MAX_RETRIES=2`)** | 0.783 | **0.913** | 0.717 | **0.848** | **0.862** | **0.899** |

The loop was triggered on 5 of 23 questions and recovered the gold chunk in 3 (H01, H03, H05);
R11 and H02 still failed after 2 retries (mean retries per regulation question: 0.30). The 3 recoveries explain +13 points;
the rest of the gap is run-to-run variance of the local model (temperature 0.1).

### 5.4 Faithfulness & groundedness — measured
| Run | Faithfulness (claim-level judge) | Groundedness (in-graph evaluator) | Citation validity | Answer correctness |
|---|---|---|---|---|
| No self-correction | 0.768 | 0.783 | 0.783 | 0.696 |
| **Full** | **0.899** | **0.913** | **0.913** | **0.870** |

Self-correction adds **+17 points of answer correctness** and +13 points of faithfulness.

### 5.5 Latency per route (mean, warm models, RTX 4060 laptop) — measured
| Route | Mean | Median | Max |
|---|---|---|---|
| out_of_scope | 0.12 s | 0.06 s | 0.23 s |
| general | 2.9 s | 3.0 s | 3.0 s |
| eligibility (tool) | 7.0 s | 5.2 s | 19.2 s |
| advisor_email (excl. human time) | 5.7 s | 5.7 s | 6.0 s |
| regulation (RAG + 2 graders) | 22.9 s | 20.3 s | 47.4 s |

![latency](../eval/results/full_latency.png)
Self-correction costs ~5 s on average on the regulation route (17.9 s → 22.9 s). Latencies were
measured with the 8 GB GPU almost full (Qwen 6.1 GB + LoRA router), which slows every LLM call; the
RAG route makes 4 sequential LLM calls (route fallback, grade docs, generate, grade answer).

### 5.6 Tool & HITL — measured
Eligibility accuracy 5/6 (0.83): the one miss (E04, Franco "a2dar asagel data structures and
algorithms?") was routed to *regulation* by a confident LoRA prediction, so the tool never ran.
HITL interrupts fired in 3/3 expected cases (clarification for missing program/courses, approval
before every e-mail). End-to-end routing accuracy: 0.973.

### 5.7 Case studies (walkthrough screenshots)
1. **Conditional routing** — the same session handles a regulation question (RAG path), an
   eligibility question (tool path) and an out-of-scope question.
2. **Iterative self-correction** — a Franco question whose first retrieval is judged irrelevant;
   trace shows `rewrite_query` (retry 1) and the improved hits.

![Self-correction trace](screenshots/self_correction_trace.jpg)

![Answer after self-correction](screenshots/self_correction_answer.jpg)

3. **HITL clarification** — an eligibility question with no profile → pause → form → resume (screenshot taken before the switch to course names).

![HITL clarification](screenshots/hitl_clarification.jpg)

4. **HITL approval** — e-mail draft → revise with feedback → approve → outbox file.

![E-mail approval](screenshots/hitl_email_approval.jpg)

![E-mail sent](screenshots/hitl_email_sent.jpg)


---

## 6. Limitations & Future Work

* **Partly sample data.** The course catalog is real (AI program, 112 courses), but the bylaw text is
  synthetic; the real bylaw is longer, contains tables and scanned PDFs (needs OCR and table-aware
  chunking). Credit hours per course are missing from the source list (assumed 3 when estimating),
  and the catalog has no course descriptions, so "what is this course about" questions are weak.
* **Self-judging.** The same 9B model generates and grades; graders share its blind spots.
  Future: a separate judge model, or human-annotated faithfulness labels.
* **Small eval set** (37 questions) → wide confidence intervals; extend to 150+ with advisor-written
  questions.
* **LoRA can be confidently wrong** (0.81 alone): the confidence threshold does not catch every error, e.g. Arabic slang routed out-of-scope at high confidence.
* **Router data** is template-generated; collect real anonymized student queries.
* **No real student record**: the profile is self-reported; integrate with the SIS via an
  authenticated API.
* **E-mail sending is simulated**; real sending needs OAuth and audit logging.
* **Prerequisite logic** supports AND-prerequisites and credit-hour thresholds only; add OR-groups,
  co-requisites and concurrent registration (Article 11 exception).
* **Answer language and citations.** An English question about a course was once answered in Arabic after the
  switch to bilingual course names, and source citations such as `[course-CAI3101]` still show the code.
* Future: hybrid BM25 + dense retrieval, re-ranking, query decomposition for multi-part questions,
  streaming tokens to the UI, multi-turn memory summarisation.
