"""Model bundle loading, prediction, and prediction-artifact export. Owner: Krish.

Bundle contract: docs/INTERFACES.md, "Model bundle". Serving code (serving.py) should
only need `ModelBundle.load(path).predict(texts)`.

Export predictions (test requires --allow-test, used only after the model is frozen):
    python -m liar_shortcut_audit.inference --bundle artifacts/roberta_s42 \
        --data-dir data/raw --split validation --out artifacts/preds/roberta_s42_validation.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from liar_shortcut_audit.labels import LABELS

SUPPORTED_BUNDLE_VERSIONS = {1}


class ModelBundle:
    def __init__(self, model, tokenizer, metadata: dict, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.metadata = metadata
        self.device = device

    @classmethod
    def load(cls, bundle_dir: Path | str, device: str | None = None) -> ModelBundle:
        bundle_dir = Path(bundle_dir)
        metadata = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
        if metadata.get("bundle_format_version") not in SUPPORTED_BUNDLE_VERSIONS:
            raise ValueError(f"Unsupported bundle_format_version in {bundle_dir}")
        if tuple(metadata["labels"]) != LABELS:
            raise ValueError(f"Bundle labels {metadata['labels']} != canonical {list(LABELS)}")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForSequenceClassification.from_pretrained(bundle_dir)
        head = tuple(model.config.id2label.get(i) for i in range(model.config.num_labels))
        if head != LABELS:  # the weights' own mapping, not just bundle.json
            raise ValueError(f"Model head labels {head} != canonical {list(LABELS)}")
        tokenizer = AutoTokenizer.from_pretrained(bundle_dir)
        return cls(model, tokenizer, metadata, device)

    @property
    def model_version(self) -> str:
        return f"{self.metadata['model_name']}@{self.metadata.get('git_commit', 'unknown')[:12]}"

    @torch.no_grad()
    def predict_proba(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Return an (n, 6) array of probabilities in canonical LABELS order."""
        chunks = []
        for start in range(0, len(texts), batch_size):
            enc = self.tokenizer(list(texts[start:start + batch_size]), truncation=True,
                                 max_length=self.metadata["max_length"], padding=True,
                                 return_tensors="pt").to(self.device)
            chunks.append(torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy())
        return np.concatenate(chunks) if chunks else np.empty((0, len(LABELS)))

    def predict(self, texts: list[str]) -> list[dict]:
        """Per-text {"predicted_label", "probabilities": {label: p}}."""
        return [
            {"predicted_label": LABELS[int(p.argmax())],
             "probabilities": dict(zip(LABELS, map(float, p)))}
            for p in self.predict_proba(texts)
        ]


def export_predictions(bundle: ModelBundle, df, split: str, out_path: Path,
                       id_column: str = "example_id", label_column: str = "label") -> int:
    """Write one JSONL record per row in the shared prediction-artifact schema."""
    text_column = bundle.metadata["text_column"]
    probs = bundle.predict_proba(df[text_column].tolist())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps({
                "example_id": str(row[id_column]),
                "gold_label": row[label_column] if label_column in df.columns else None,
                "predicted_label": LABELS[int(p.argmax())],
                "probabilities": [float(x) for x in p],
                "model_name": bundle.metadata["model_name"],
                "split": split,
                "seed": bundle.metadata["seed"],
            }) + "\n" for (_, row), p in zip(df.iterrows(), probs))
    return len(df)


def main(argv=None) -> None:
    from liar_shortcut_audit.data import load_liar_split

    parser = argparse.ArgumentParser(description="Export predictions for one split.")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--id-column", default="example_id")
    parser.add_argument("--allow-test", action="store_true",
                        help="required for --split test; only after the model is frozen")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        parser.error("Test predictions need --allow-test (model must be frozen first).")
    bundle = ModelBundle.load(args.bundle)
    n = export_predictions(bundle, load_liar_split(args.split, args.data_dir), args.split,
                           args.out, args.id_column)
    print(f"wrote {n} predictions to {args.out}")


if __name__ == "__main__":
    main()
