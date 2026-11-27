"""RoBERTa text-only fine-tuning entry point. Owner: Krish.

Trains on the official train split, selects the checkpoint by validation macro-F1,
and writes a model bundle (see docs/INTERFACES.md, "Model bundle"). Test labels are
never loaded here; test predictions are exported later via `inference.py`.

Usage:
    python -m liar_shortcut_audit.train_transformer \
        --config configs/roberta_base.yaml --data-dir data/raw --output-dir artifacts/roberta_s42
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from liar_shortcut_audit.data import load_liar_split
from liar_shortcut_audit.labels import ID_TO_LABEL, LABEL_TO_ID, LABELS, encode_labels

BUNDLE_FORMAT_VERSION = 1
TRAIN_SPLIT, VALIDATION_SPLIT = "train", "validation"


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if config["num_labels"] != len(LABELS):
        raise ValueError(f"num_labels={config['num_labels']} but labels.py has {len(LABELS)}")
    return config


def make_loader(tokenizer, texts, label_ids, max_length, batch_size, shuffle, seed=0):
    enc = tokenizer(list(texts), truncation=True, max_length=max_length)
    rows = [
        {"input_ids": ids, "attention_mask": mask, "labels": y}
        for ids, mask, y in zip(enc["input_ids"], enc["attention_mask"], label_ids)
    ]

    def collate(batch):
        labels = torch.tensor([r["labels"] for r in batch])
        out = tokenizer.pad([{k: v for k, v in r.items() if k != "labels"} for r in batch],
                            return_tensors="pt")
        out["labels"] = labels
        return out

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=generator)


@torch.no_grad()
def predict_logits(model, loader, device) -> np.ndarray:
    model.eval()
    chunks = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        chunks.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(chunks)


def score(gold_ids, pred_ids) -> dict:
    return {
        "macro_f1": float(f1_score(gold_ids, pred_ids, average="macro",
                                   labels=list(range(len(LABELS))), zero_division=0)),
        "accuracy": float(accuracy_score(gold_ids, pred_ids)),
    }


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def git_dirty() -> bool | None:
    """True if tracked files under src/ or configs/ differ from HEAD (untracked ignored)."""
    try:
        return bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "configs"],
            text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def save_bundle(model, tokenizer, output_dir: Path, metadata: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    bundle = {"bundle_format_version": BUNDLE_FORMAT_VERSION, "labels": list(LABELS), **metadata}
    (output_dir / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")


def train(config: dict, data_dir: Path, output_dir: Path) -> dict:
    seed = config["seed"]
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_col, label_col = config["text_column"], config["label_column"]

    train_df = load_liar_split(TRAIN_SPLIT, data_dir)
    val_df = load_liar_split(VALIDATION_SPLIT, data_dir)
    if config.get("max_train_examples"):  # smoke runs only; full validation is always kept
        train_df = train_df.sample(n=config["max_train_examples"], random_state=seed)

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"], num_labels=len(LABELS), id2label=ID_TO_LABEL, label2id=LABEL_TO_ID,
    ).to(device)

    train_loader = make_loader(tokenizer, train_df[text_col], encode_labels(train_df[label_col]),
                               config["max_length"], config["train_batch_size"], True, seed)
    val_gold = encode_labels(val_df[label_col])
    val_loader = make_loader(tokenizer, val_df[text_col], val_gold, config["max_length"],
                             config["eval_batch_size"], False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    total_steps = len(train_loader) * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(config.get("warmup_ratio", 0.0) * total_steps), total_steps)
    use_amp = device.type == "cuda" and config.get("fp16", False)
    scaler = torch.amp.GradScaler(enabled=use_amp)

    history, best, started = [], None, time.time()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, enabled=use_amp):
                loss = model(**batch).loss
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("max_grad_norm", 1.0))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()

        metrics = score(val_gold, predict_logits(model, val_loader, device).argmax(-1))
        record = {"epoch": epoch, "train_loss": running / len(train_loader),
                  **{f"val_{k}": v for k, v in metrics.items()}}
        history.append(record)
        print(json.dumps(record))

        # Validation macro-F1 is the only selection criterion; ties keep the earlier epoch.
        if best is None or metrics["macro_f1"] > best["val_macro_f1"]:
            best = record
            save_bundle(model, tokenizer, output_dir, {
                "model_name": config.get("run_name", "roberta-base-text-only"),
                "base_model": config["model_name"],
                "text_column": text_col,
                "max_length": config["max_length"],
                "seed": seed,
                "selected_checkpoint": record,
                "selection_metric": "validation macro_f1",
                "git_commit": git_commit(),
                "git_dirty_src_or_configs": git_dirty(),
                "created_at": datetime.now(UTC).isoformat(),
                "config": config,
            })

    summary = {"best": best, "history": history, "device": str(device),
               "train_seconds": round(time.time() - started, 1),
               "n_train": len(train_df), "n_validation": len(val_df)}
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2),
                                                      encoding="utf-8")
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="override config seed")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    summary = train(config, args.data_dir, args.output_dir)
    print(json.dumps(summary["best"]))


if __name__ == "__main__":
    main()
