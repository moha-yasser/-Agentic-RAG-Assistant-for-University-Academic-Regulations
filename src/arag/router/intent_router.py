"""Hybrid intent router: LoRA-tuned multilingual classifier first, LLM fallback.

The small classifier (~1 ms on GPU, deterministic) handles the bulk of traffic;
when it is unsure (softmax < LORA_CONFIDENCE) or not trained yet, the LLM decides.
"""
import json
import re
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field

from arag import prompts
from arag.config import settings
from arag.graph.state import INTENTS


class RouteDecision(BaseModel):
    intent: Literal["regulation", "eligibility", "advisor_email", "general", "out_of_scope"]
    confidence: float = Field(ge=0, le=1)


def llm_route(question: str) -> tuple[str, float]:
    from arag.llm import structured

    d = structured(RouteDecision).invoke([("system", prompts.ROUTER), ("user", question)])
    return d.intent, float(d.confidence)


class LoraRouter:
    def __init__(self, adapter_dir):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        meta = json.loads((adapter_dir / "labels.json").read_text(encoding="utf-8"))
        self.labels = meta["labels"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(adapter_dir)
        base = AutoModelForSequenceClassification.from_pretrained(meta["base_model"], num_labels=len(self.labels))
        self.model = PeftModel.from_pretrained(base, adapter_dir).to(self.device).eval()
        self.torch = torch

    def predict(self, text: str) -> tuple[str, float]:
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=96).to(self.device)
        with self.torch.no_grad():
            probs = self.model(**enc).logits.softmax(-1)[0]
        i = int(probs.argmax())
        return self.labels[i], float(probs[i])


@lru_cache
def lora_router() -> LoraRouter | None:
    if not (settings.lora_adapter_dir / "labels.json").exists():
        return None
    return LoraRouter(settings.lora_adapter_dir)


def route(question: str, mode: str | None = None) -> dict:
    mode = mode or settings.router_mode
    clf = lora_router() if mode in ("auto", "lora") else None
    if clf:
        intent, conf = clf.predict(question)
        if mode == "lora" or conf >= settings.lora_confidence:
            return {"intent": intent, "confidence": conf, "source": "lora"}
        llm_intent, llm_conf = llm_route(question)
        return {"intent": llm_intent, "confidence": llm_conf, "source": f"lora({intent}:{conf:.2f})->llm"}
    intent, conf = llm_route(question)
    return {"intent": intent, "confidence": conf, "source": "llm"}


_MULTI = re.compile(r"\b(and|also|compare|difference|vs|versus)\b|و?كمان|الفرق|مقارنة|وايه|و إيه", re.I)


def complexity(question: str) -> str:
    """Cheap heuristic: multi-part / comparative / long questions retrieve more chunks."""
    multi = question.count("?") + question.count("؟") > 1 or _MULTI.search(question)
    return "complex" if multi or len(question.split()) > 30 else "simple"


assert set(RouteDecision.model_fields["intent"].annotation.__args__) == set(INTENTS)
