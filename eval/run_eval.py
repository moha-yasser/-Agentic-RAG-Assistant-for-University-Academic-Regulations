"""End-to-end evaluation of the agentic RAG graph.

Metrics
- Routing accuracy (end-to-end intent vs gold)
- Retrieval: Hit@k, Recall@k, MRR against gold chunk ids — first pass vs after self-correction
- Context precision: share of retrieved chunks the evaluator node kept that are gold
- Faithfulness: LLM-judge, share of answer claims supported by the retrieved context
- Groundedness: share of answers the in-graph evaluator marked grounded; citation validity
- Answer correctness: LLM-judge vs short reference answer
- Eligibility accuracy (tool branch), HITL interrupt triggering
- Latency per route (ms), number of self-correction retries

Usage:  python eval/run_eval.py [--max-retries 2] [--router auto|lora|llm] [--tag name]
"""
import argparse
import json
import re
import sys
import time
import uuid
from pathlib import Path

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arag.agent import stream_turn  # noqa: E402
from arag.graph.builder import build_graph  # noqa: E402
from arag.llm import structured  # noqa: E402


class Faithfulness(BaseModel):
    total_claims: int
    supported_claims: int


class Correct(BaseModel):
    correct: bool
    reason: str


FAITH = """Split the ANSWER into atomic factual claims and count how many are directly supported by the CONTEXT.
Ignore polite filler and suggestions to contact the advisor.
CONTEXT:\n{context}\n\nANSWER:\n{answer}"""

CORRECT = """Does the ANSWER state the key facts of the REFERENCE (it may add correct detail; language may differ)?
QUESTION: {question}\nREFERENCE: {reference}\nANSWER: {answer}"""


def run_case(graph, case, router, max_retries):
    thread = str(uuid.uuid4())
    over = {"max_retries": max_retries, **({"router_mode": router} if router else {})}
    profile = case.get("profile")
    t0 = time.perf_counter()
    events = list(stream_turn(graph, thread, case["question"], profile=profile, **over))
    interrupts = []
    while events and events[-1][0] == "__interrupt__":
        payload = events[-1][1]
        interrupts.append(payload["type"])
        resume = case.get("clarify_reply", "CS") if payload["type"] == "clarification" else {"action": case.get("approval", "approve")}
        events = list(stream_turn(graph, thread, resume=resume, **over))
    latency = (time.perf_counter() - t0) * 1000  # simulated human replies are instant
    return graph.get_state({"configurable": {"thread_id": thread}}).values, interrupts, latency


def retrieval_metrics(trace, gold):
    passes = [[h[0] for h in s["hits"]] for s in trace if s["node"] == "retrieve"]
    out = {}
    for name, ids in (("first", passes[0] if passes else []), ("final", passes[-1] if passes else [])):
        ranks = [i + 1 for i, d in enumerate(ids) if d in gold]
        out[f"hit_{name}"] = float(bool(ranks))
        out[f"recall_{name}"] = len(set(ids) & set(gold)) / len(gold)
        out[f"mrr_{name}"] = 1 / ranks[0] if ranks else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--router", choices=["auto", "lora", "llm"], default=None)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cases = [json.loads(l) for l in (ROOT / "eval" / "eval_set.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cases = cases[: args.limit] if args.limit else cases
    graph = build_graph(MemorySaver())
    run_case(graph, {"question": "warm-up: what is a credit hour?"}, args.router, 0)  # load models before timing
    rows = []
    for c in cases:
        s, interrupts, latency = run_case(graph, c, args.router, args.max_retries)
        trace = s.get("trace", [])
        row = {"id": c["id"], "question": c["question"], "expected_intent": c["expected_intent"],
               "intent": s.get("intent"), "route_source": s.get("route_source"),
               "route_ok": s.get("intent") == c["expected_intent"], "latency_ms": round(latency),
               "retries": s.get("retries", 0), "interrupts": ",".join(interrupts),
               "answer": s.get("answer", "")}
        if c.get("expects_interrupt"):
            row["hitl_ok"] = c["expects_interrupt"] in interrupts
        if c["expected_intent"] == "regulation" and s.get("intent") == "regulation":
            row.update(retrieval_metrics(trace, c["gold_ids"]))
            kept = s.get("relevant_ids", [])
            row["context_precision"] = (len(set(kept) & set(c["gold_ids"])) / len(kept)) if kept else 0.0
            g = s.get("grade", {})
            row["grounded"] = float(bool(g.get("grounded")))
            ctx = "\n\n".join(f"[{d['doc_id']}] {d['content']}" for d in s.get("documents", []) if d["doc_id"] in kept)
            cited = set(re.findall(r"\[((?:art|course|program)-[A-Za-z0-9]+)\]", s.get("answer", "")))
            row["citation_valid"] = float(cited <= set(kept)) if cited else 0.0
            f = structured(Faithfulness).invoke(FAITH.format(context=ctx or "(empty)", answer=s["answer"]))
            row["faithfulness"] = min(1.0, f.supported_claims / f.total_claims) if f.total_claims else 0.0
            row["correct"] = float(structured(Correct).invoke(CORRECT.format(
                question=c["question"], reference=c["reference"], answer=s["answer"])).correct)
        if "expected_eligible" in c:
            res = (s.get("tool_result") or {}).get("results") or [{}]
            row["eligibility_ok"] = res[0].get("eligible") == c["expected_eligible"]
        rows.append(row)
        print(f"{c['id']:<4} intent={row['intent']:<13} ok={row['route_ok']!s:<5} {row['latency_ms']:>6} ms  retries={row['retries']}")

    df = pd.DataFrame(rows)
    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.tag}_rows.csv", index=False, encoding="utf-8-sig")

    reg = df[df.expected_intent == "regulation"]
    mean = lambda col, d=reg: round(float(d[col].mean()), 3) if col in d and d[col].notna().any() else None  # noqa: E731
    summary = {
        "tag": args.tag, "max_retries": args.max_retries, "router": args.router or "config", "n": len(df),
        "routing_accuracy": round(float(df.route_ok.mean()), 3),
        "retrieval": {k: mean(k) for k in ["hit_first", "hit_final", "recall_first", "recall_final", "mrr_first", "mrr_final"]},
        "context_precision": mean("context_precision"), "faithfulness": mean("faithfulness"),
        "groundedness": mean("grounded"), "citation_validity": mean("citation_valid"),
        "answer_correctness": mean("correct"), "mean_retries_regulation": mean("retries"),
        "eligibility_accuracy": mean("eligibility_ok", df[df.get("eligibility_ok").notna()]) if "eligibility_ok" in df else None,
        "hitl_trigger_rate": mean("hitl_ok", df[df.get("hitl_ok").notna()]) if "hitl_ok" in df else None,
        "latency_ms_by_route": df.groupby("expected_intent").latency_ms.agg(["mean", "median", "max"]).round(0).to_dict("index"),
    }
    (out / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lat = df.groupby("expected_intent").latency_ms.mean().sort_values() / 1000
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(lat.index, lat.values, color="#3b6ea8")
    ax.set_xlabel("mean latency (s)")
    ax.set_title(f"Latency per route ({args.tag})")
    for y, v in enumerate(lat.values):
        ax.text(v, y, f" {v:.1f}s", va="center")
    fig.tight_layout()
    fig.savefig(out / f"{args.tag}_latency.png", dpi=150)


if __name__ == "__main__":
    main()
