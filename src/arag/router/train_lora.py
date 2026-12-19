"""PEFT bonus: LoRA fine-tuning of a small multilingual encoder for intent routing.

Only the low-rank adapters on attention query/value (+ the classifier head) are
trained: ~0.3% of the parameters, a few MB on disk, minutes on a laptop GPU.

Usage:  python -m arag.router.train_lora [--base xlm-roberta-base] [--epochs 8]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from arag.config import ROOT, settings
from arag.graph.state import INTENTS


def batches(df, tok, bs, shuffle, label2id):
    idx = np.random.permutation(len(df)) if shuffle else np.arange(len(df))
    for i in range(0, len(df), bs):
        part = df.iloc[idx[i:i + bs]]
        enc = tok(list(part.text), padding=True, truncation=True, max_length=96, return_tensors="pt")
        enc["labels"] = torch.tensor([label2id[l] for l in part.label])
        yield enc


@torch.no_grad()
def predict(model, tok, texts, device, bs=64):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        out += model(**enc).logits.argmax(-1).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default=str(settings.lora_adapter_dir))
    args = ap.parse_args()
    torch.manual_seed(13)
    np.random.seed(13)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = ROOT / "data" / "intent"
    full = pd.read_csv(data / "train.csv")
    test = pd.read_csv(data / "test.csv")
    train, val = train_test_split(full, test_size=0.15, stratify=full.label, random_state=13)
    label2id = {l: i for i, l in enumerate(INTENTS)}

    tok = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(INTENTS), id2label=dict(enumerate(INTENTS)), label2id=label2id)
    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.1,
                      target_modules=["query", "value"])
    model = get_peft_model(base, lora).to(device)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    # class-weighted loss: slot templates make regulation/eligibility far more frequent
    counts = train.label.value_counts()
    weights = torch.tensor([len(train) / (len(INTENTS) * counts.get(l, 1)) for l in INTENTS], dtype=torch.float).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.bs - 1) // args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best_f1, history, out = -1.0, [], Path(args.out)
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for b in batches(train, tok, args.bs, True, label2id):
            b = b.to(device)
            labels = b.pop("labels")
            loss = loss_fn(model(**b).logits, labels)
            loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
            total_loss += loss.item()
        val_pred = predict(model, tok, list(val.text), device)
        f1 = f1_score([label2id[l] for l in val.label], val_pred, average="macro")
        history.append({"epoch": epoch, "loss": round(total_loss, 4), "val_macro_f1": round(f1, 4)})
        print(history[-1])
        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(out)
            tok.save_pretrained(out)
    train_seconds = time.time() - t_start

    # reload best adapter and evaluate on the hand-written held-out test set
    from peft import PeftModel
    base = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=len(INTENTS))
    model = PeftModel.from_pretrained(base, out).to(device)
    t0 = time.perf_counter()
    pred = predict(model, tok, list(test.text), device, bs=1)
    ms = (time.perf_counter() - t0) * 1000 / len(test)
    y = [label2id[l] for l in test.label]
    report = classification_report(y, pred, labels=list(range(len(INTENTS))), target_names=INTENTS, output_dict=True, zero_division=0)
    metrics = {
        "base_model": args.base, "lora_rank": args.rank, "trainable_params": trainable, "total_params": total,
        "trainable_pct": round(100 * trainable / total, 3), "train_size": len(train), "val_size": len(val),
        "test_size": len(test), "train_seconds": round(train_seconds, 1), "device": device,
        "best_val_macro_f1": round(best_f1, 4), "test_accuracy": round(report["accuracy"], 4),
        "test_macro_f1": round(report["macro avg"]["f1-score"], 4), "latency_ms_per_query": round(ms, 2),
        "per_class": {k: {m: round(v, 3) for m, v in report[k].items()} for k in INTENTS},
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(len(INTENTS)))).tolist(),
        "history": history,
    }
    (out / "labels.json").write_text(json.dumps({"labels": INTENTS, "base_model": args.base}, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("test_accuracy", "test_macro_f1", "latency_ms_per_query", "trainable_pct")}, indent=2))


if __name__ == "__main__":
    main()
