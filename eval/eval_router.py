"""Compare intent routers on the held-out test set: LoRA classifier vs LLM vs hybrid (auto).

Usage:  python eval/eval_router.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arag.router.intent_router import lora_router, route  # noqa: E402


def main():
    test = pd.read_csv(ROOT / "data" / "intent" / "test.csv")
    modes = ["llm"] + (["lora", "auto"] if lora_router() else [])
    lora_router() and lora_router().predict("warm-up")  # exclude model loading from latency
    results, rows = {}, []
    for mode in modes:
        preds, times, llm_calls = [], [], 0
        for text in test.text:
            t0 = time.perf_counter()
            r = route(text, mode)
            times.append((time.perf_counter() - t0) * 1000)
            preds.append(r["intent"])
            llm_calls += "llm" in r["source"]
        results[mode] = {
            "accuracy": round(accuracy_score(test.label, preds), 3),
            "macro_f1": round(f1_score(test.label, preds, average="macro"), 3),
            "mean_latency_ms": round(sum(times) / len(times), 1),
            "llm_call_rate": round(llm_calls / len(test), 3),
        }
        rows += [{"mode": mode, "text": t, "gold": g, "pred": p} for t, g, p in zip(test.text, test.label, preds)]
        print(mode, results[mode])
    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "router_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "router_predictions.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
