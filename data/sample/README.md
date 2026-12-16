# ⚠️ SAMPLE DATA — replace before submission

Everything in this folder is a **synthetic sample** written to look like a typical
Egyptian credit-hour faculty bylaw ("Faculty of Computers & AI, Sample University").
It is NOT the regulation of any real institution.

The course spec requires the team to **collect and clean the real data themselves**.
Replace these files with your own faculty's documents, keeping the same formats:

| File | Format | Used by |
|---|---|---|
| `regulations.md` | Markdown. One `## Article N — Title` section per article; English then Arabic text. | Vector store (RAG) |
| `courses.json` | List of course objects (code, names, credits, prerequisites, programs, descriptions). | Vector store + prerequisite tool |
| `programs.json` | Program objects with graduation requirements. | Vector store + prerequisite tool |

After replacing, re-run: `python -m arag.ingestion.ingest --rebuild`.
Then update `eval/eval_set.jsonl` so the gold article ids match your real articles.
