"""
trainer.py
----------
Training pipeline for the Event Classifier Head.

Implements the full Training branch of the pipeline diagram:

  Labelled dataset (JSON)
    → DataLoader (batch · shuffle · collate)
    → Forward pass (TransformerEncoder + EventClassifierHead)
    → Loss computation (CrossEntropyLoss)
    → Backward pass (loss.backward() · gradients)
    → Optimizer step (AdamW · lr scheduler)
    → Validation + checkpoint (F1 score · torch.save())
    → Save fine-tuned model (model.save_pretrained())

Usage
-----
    from analyzer.trainer import ModelTrainer
    trainer = ModelTrainer(encoder, tokenizer, output_dir="model_output")
    trainer.train("data/labels_train.json", val_path="data/labels_val.json")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR

from .classifier import EventClassifierHead, NUM_CLASSES
from .dataset import AnnotatedDataset, build_dataloader

try:
    from sklearn.metrics import classification_report, f1_score
    _SKLEARN = True
except ImportError:
    _SKLEARN = False


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_LR         = 2e-5
DEFAULT_EPOCHS     = 5
DEFAULT_BATCH_SIZE = 16
DEFAULT_DROPOUT    = 0.1
CHECKPOINT_FILE    = "classifier_head.pt"
HISTORY_FILE       = "training_history.json"


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class ModelTrainer:
    """
    Trains EventClassifierHead on annotated (sentence, label) pairs.

    Two training modes
    ------------------
    freeze_encoder=True  (default)
        Only the classifier head weights are updated.
        Fast, works well even with small datasets (< 500 examples).
        Recommended for first training runs.

    freeze_encoder=False  (--fine-tune flag)
        Both the encoder and the head are updated end-to-end.
        Slower, needs more data (> 1000 examples), but achieves higher accuracy.
        The fine-tuned encoder is saved via model.save_pretrained().

    Parameters
    ----------
    encoder        : TransformerEncoder
    tokenizer      : DocumentTokenizer
    output_dir     : directory for checkpoints and saved models
    freeze_encoder : whether to freeze encoder weights during training
    lr             : learning rate for AdamW
    dropout        : dropout applied inside the classifier head
    """

    def __init__(
        self,
        encoder,
        tokenizer,
        output_dir: str = "model_output",
        freeze_encoder: bool = True,
        lr: float = DEFAULT_LR,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        self.encoder        = encoder
        self.tokenizer      = tokenizer
        self.output_dir     = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.freeze_encoder = freeze_encoder
        self.lr             = lr

        hidden_size = encoder.model.config.hidden_size
        self.head   = EventClassifierHead(hidden_size, NUM_CLASSES, dropout)

        if freeze_encoder:
            for param in encoder.model.parameters():
                param.requires_grad = False

        self.criterion = nn.CrossEntropyLoss()

    # ------------------------------------------------------------------
    def train(
        self,
        train_path: str,
        val_path: Optional[str] = None,
        epochs: int = DEFAULT_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> Dict:
        """
        Run the full training loop.

        Parameters
        ----------
        train_path : path to labelled training JSON
        val_path   : path to labelled validation JSON (optional but recommended)
        epochs     : number of training epochs
        batch_size : sentences per batch

        Returns
        -------
        dict  — training history with per-epoch loss and val_f1
        """
        train_ds     = AnnotatedDataset.from_json(train_path)
        train_loader = build_dataloader(train_ds, self.tokenizer, batch_size, shuffle=True)

        val_loader = None
        if val_path and Path(val_path).exists():
            val_ds     = AnnotatedDataset.from_json(val_path)
            val_loader = build_dataloader(val_ds, self.tokenizer, batch_size, shuffle=False)

        print(f"\nTraining set : {len(train_ds)} sentences  {train_ds.label_counts()}")
        if val_loader:
            print(f"Validation   : {len(val_ds)} sentences  {val_ds.label_counts()}")
        print(f"Epochs       : {epochs}   batch={batch_size}   lr={self.lr}")
        print(f"Freeze enc.  : {self.freeze_encoder}")
        print()

        # ── Optimizer + lr scheduler ──────────────────────────────────
        trainable = list(self.head.parameters())
        if not self.freeze_encoder:
            trainable += list(self.encoder.model.parameters())

        optimizer     = AdamW(trainable, lr=self.lr, weight_decay=0.01)
        total_steps   = len(train_loader) * epochs
        scheduler     = LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=0.0,
            total_iters=total_steps,
        )

        history: List[Dict] = []
        best_f1   = 0.0
        best_ckpt = self.output_dir / CHECKPOINT_FILE

        for epoch in range(1, epochs + 1):
            # ── Forward + backward pass ───────────────────────────────
            self.head.train()
            if not self.freeze_encoder:
                self.encoder.model.train()

            total_loss, steps = 0.0, 0

            for batch in train_loader:
                optimizer.zero_grad()

                # Forward pass: encoder → classifier head
                grad_ctx = torch.enable_grad() if not self.freeze_encoder else torch.no_grad()
                with grad_ctx:
                    embeddings = self.encoder.encode(
                        batch["input_ids"],
                        batch["attention_mask"],
                    )

                logits = self.head(embeddings)

                # Loss computation (CrossEntropyLoss includes softmax)
                loss = self.criterion(logits, batch["labels"])

                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)

                # Optimizer + lr scheduler step
                optimizer.step()
                scheduler.step()

                total_loss += loss.item()
                steps      += 1

            avg_loss = total_loss / max(steps, 1)

            # ── Validation + checkpoint ───────────────────────────────
            val_f1   = None
            val_info = ""
            if val_loader:
                val_f1, report = self._evaluate(val_loader)
                val_info = f"  val_f1={val_f1:.4f}"
                if val_f1 > best_f1:
                    best_f1 = val_f1
                    self.head.save(str(best_ckpt))
                    val_info += "  [checkpoint saved]"
            else:
                # No validation set: save every epoch
                self.head.save(str(best_ckpt))

            print(f"  Epoch {epoch}/{epochs}  loss={avg_loss:.4f}{val_info}")
            history.append({"epoch": epoch, "loss": round(avg_loss, 6), "val_f1": val_f1})

        # ── Save fine-tuned encoder ───────────────────────────────────
        if not self.freeze_encoder:
            enc_dir = self.output_dir / "encoder"
            self.encoder.model.save_pretrained(str(enc_dir))
            self.tokenizer.tokenizer.save_pretrained(str(enc_dir))
            print(f"\nFine-tuned encoder saved → {enc_dir}")

        # Print final classification report if sklearn available
        if val_loader and _SKLEARN:
            _, report = self._evaluate(val_loader, verbose=True)
            print("\nFinal classification report (validation):")
            print(report)

        # Persist history
        hist_path = self.output_dir / HISTORY_FILE
        with open(hist_path, "w") as fh:
            json.dump(history, fh, indent=2)

        print(f"\nTraining complete.")
        print(f"  Best val_F1   : {best_f1:.4f}")
        print(f"  Checkpoint    : {best_ckpt}")
        print(f"  History saved : {hist_path}")

        return {"history": history, "best_f1": best_f1, "checkpoint": str(best_ckpt)}

    # ------------------------------------------------------------------
    def _evaluate(self, loader, verbose: bool = False):
        """Compute macro-F1 and optionally return a classification report."""
        self.head.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in loader:
                embeddings = self.encoder.encode(
                    batch["input_ids"], batch["attention_mask"]
                )
                logits = self.head(embeddings)
                preds  = logits.argmax(dim=-1).cpu().tolist()
                all_preds.extend(preds)
                all_labels.extend(batch["labels"].cpu().tolist())

        if _SKLEARN:
            f1     = f1_score(all_labels, all_preds, average="macro", zero_division=0)
            report = (
                classification_report(
                    all_labels, all_preds,
                    target_names=["neutral", "milestone", "catalyst"],
                    zero_division=0,
                )
                if verbose else ""
            )
        else:
            correct = sum(p == l for p, l in zip(all_preds, all_labels))
            f1      = correct / max(len(all_preds), 1)
            report  = f"Accuracy (no sklearn): {f1:.4f}"

        return f1, report
