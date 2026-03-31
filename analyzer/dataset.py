"""
dataset.py
----------
Labelled dataset utilities for training the Event Classifier Head.

Data format (JSON)
------------------
A JSON array where each element has:
  "text"  : str  — the sentence or text fragment
  "label" : str  — one of "neutral", "milestone", "catalyst"

Example file (data/labels.json):
  [
    {"text": "IONSolv Performance Demonstrated: laboratory testing achieved", "label": "milestone"},
    {"text": "The solar program will advance work on recovery pathways in Q2", "label": "catalyst"},
    {"text": "E: info@company.com.au", "label": "neutral"},
    {"text": "P: 08 8368 8888", "label": "neutral"}
  ]

Workflow
--------
  1. Run:  python main.py report.pdf --export-sentences > data/to_label.json
  2. Open data/to_label.json, fill in each "label" field.
  3. Run:  python train.py --train data/to_label.json
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset

from .classifier import LABEL_MAP


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class AnnotatedDataset(Dataset):
    """
    In-memory dataset of (text, label) pairs.

    Parameters
    ----------
    items : list of dicts with "text" and "label" keys.
    """

    def __init__(self, items: List[Dict[str, Any]]) -> None:
        # Validate labels at load time so training errors surface early
        invalid = [
            (i, d["label"])
            for i, d in enumerate(items)
            if d.get("label") not in LABEL_MAP
        ]
        if invalid:
            bad = ", ".join(f"[{i}] '{lab}'" for i, lab in invalid[:5])
            raise ValueError(
                f"Unknown labels in dataset: {bad}. "
                f"Valid labels: {list(LABEL_MAP)}"
            )
        self._items = items

    # ------------------------------------------------------------------
    @classmethod
    def from_json(cls, path: str) -> "AnnotatedDataset":
        """Load from a JSON file."""
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(data)

    @classmethod
    def from_list(cls, texts: List[str], labels: List[str]) -> "AnnotatedDataset":
        """Build from parallel text / label lists."""
        return cls([{"text": t, "label": l} for t, l in zip(texts, labels)])

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self._items[idx]
        return {"text": item["text"], "label": LABEL_MAP[item["label"]]}

    # ------------------------------------------------------------------
    def texts(self) -> List[str]:
        return [d["text"] for d in self._items]

    def label_names(self) -> List[str]:
        return [d["label"] for d in self._items]

    def label_counts(self) -> Dict[str, int]:
        from collections import Counter
        return dict(Counter(self.label_names()))

    # ------------------------------------------------------------------
    def save_json(self, path: str) -> None:
        """Save the dataset back to a JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self._items, fh, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# DataLoader builder
# ---------------------------------------------------------------------------

def build_dataloader(
    dataset: AnnotatedDataset,
    tokenizer,
    batch_size: int = 16,
    shuffle: bool = True,
) -> DataLoader:
    """
    Build a PyTorch DataLoader that tokenizes sentences on-the-fly.

    The collate function batches raw text strings, tokenizes them with the
    DocumentTokenizer, and returns padded tensors ready for the encoder.

    Parameters
    ----------
    dataset    : AnnotatedDataset
    tokenizer  : DocumentTokenizer instance
    batch_size : number of sentences per batch
    shuffle    : whether to shuffle between epochs (True for training)

    Returns
    -------
    torch.utils.data.DataLoader
    """

    def _collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        texts  = [item["text"]  for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        encoded = tokenizer.encode(texts)
        return {
            "input_ids":      encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels":         labels,
        }

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_collate,
    )


# ---------------------------------------------------------------------------
# Sentence export helper (for annotation workflow)
# ---------------------------------------------------------------------------

def export_sentences_for_labelling(sentences: List[str], path: str) -> None:
    """
    Write an unlabelled JSON file that the user can annotate.

    Each entry has "text" and an empty "label" field to fill in.
    Valid labels: "neutral", "milestone", "catalyst"
    """
    records = [{"text": s, "label": ""} for s in sentences]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, ensure_ascii=False)
    print(f"Exported {len(records)} sentences to {path}")
    print('Fill in each "label" field with: neutral | milestone | catalyst')
