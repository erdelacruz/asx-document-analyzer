#!/usr/bin/env python3
"""
train.py
--------
Training entry point for the Document Analyzer event classifier.

This script implements the Training branch of the pipeline:

  Labelled dataset (JSON)
    → DataLoader (batch · shuffle · collate)
    → Forward pass (TransformerEncoder + EventClassifierHead)
    → CrossEntropyLoss
    → Backward pass + gradients
    → AdamW + lr scheduler
    → Validation + F1 checkpoint
    → Save fine-tuned model

Workflow
--------
Step 1 — Export sentences from a PDF for labelling:
    python main.py report.pdf --export-sentences data/to_label.json

Step 2 — Open data/to_label.json and fill in each "label" field:
    Valid values: "neutral"  |  "milestone"  |  "catalyst"
    Save as data/labels_train.json (and optionally data/labels_val.json)

Step 3 — Train:
    python train.py --train data/labels_train.json
    python train.py --train data/labels_train.json --val data/labels_val.json
    python train.py --train data/labels_train.json --epochs 10 --fine-tune

Step 4 — Run inference with the trained model:
    python main.py report.pdf --checkpoint model_output/classifier_head.pt

Label guide
-----------
  milestone  — sentence describes something already completed / achieved
               e.g. "Initial bench-scale testing achieved greater than 85%"
               e.g. "IONSolv Performance Demonstrated"

  catalyst   — sentence describes something upcoming, planned, or in progress
               e.g. "The solar program will advance work on recovery pathways"
               e.g. "Next Stage IONSolv Focus: program will commence next phase"

  neutral    — contact info, boilerplate, addresses, disclaimers, anything else
               e.g. "E: info@company.com.au"
               e.g. "P: 08 8368 8888"
               e.g. "This announcement has been approved for release by the Board"
"""

import argparse
import sys
from pathlib import Path

from analyzer.tokenizer import DocumentTokenizer
from analyzer.encoder import TransformerEncoder
from analyzer.trainer import ModelTrainer, DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_LR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train",
        description="Train the event classifier head on labelled sentence data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  # Basic training (head-only, fast):
  python train.py --train data/labels_train.json

  # With validation set:
  python train.py --train data/labels_train.json --val data/labels_val.json

  # More epochs, larger batch:
  python train.py --train data/labels_train.json --epochs 10 --batch-size 32

  # Fine-tune full encoder (slower, needs more data):
  python train.py --train data/labels_train.json --fine-tune

  # Use the trained model:
  python main.py report.pdf --checkpoint model_output/classifier_head.pt
""",
    )

    # Data arguments
    parser.add_argument(
        "--train", required=True, metavar="PATH",
        help="Path to labelled training JSON file",
    )
    parser.add_argument(
        "--val", default=None, metavar="PATH",
        help="Path to labelled validation JSON file (optional but recommended)",
    )

    # Training hyper-parameters
    parser.add_argument(
        "--epochs", type=int, default=DEFAULT_EPOCHS, metavar="N",
        help=f"Number of training epochs (default: {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE, metavar="N",
        help=f"Sentences per batch (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--lr", type=float, default=DEFAULT_LR, metavar="FLOAT",
        help=f"Learning rate for AdamW (default: {DEFAULT_LR})",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.1, metavar="FLOAT",
        help="Dropout rate inside the classifier head (default: 0.1)",
    )

    # Model arguments
    parser.add_argument(
        "--model", default="ProsusAI/finbert", metavar="HF_MODEL",
        help="HuggingFace model to use (default: ProsusAI/finbert)",
    )
    parser.add_argument(
        "--fine-tune", action="store_true",
        help=(
            "Fine-tune the full encoder (default: only train the classifier head). "
            "Requires more data and is significantly slower."
        ),
    )
    parser.add_argument(
        "--output-dir", default="model_output", metavar="DIR",
        help="Directory for checkpoints and saved model (default: model_output)",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    # Validate inputs
    train_path = Path(args.train)
    if not train_path.exists():
        print(f"Error: training file not found — {train_path}", file=sys.stderr)
        sys.exit(1)

    if args.val and not Path(args.val).exists():
        print(f"Error: validation file not found — {args.val}", file=sys.stderr)
        sys.exit(1)

    # ── Load tokenizer + encoder ──────────────────────────────────────
    print(f"Loading tokenizer ({args.model}) …")
    try:
        tokenizer = DocumentTokenizer(model_name=args.model)
    except (ImportError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading encoder  ({args.model}) …")
    try:
        encoder = TransformerEncoder(model_name=args.model)
    except (ImportError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # ── Run training ──────────────────────────────────────────────────
    trainer = ModelTrainer(
        encoder        = encoder,
        tokenizer      = tokenizer,
        output_dir     = args.output_dir,
        freeze_encoder = not args.fine_tune,
        lr             = args.lr,
        dropout        = args.dropout,
    )

    result = trainer.train(
        train_path = str(train_path),
        val_path   = args.val,
        epochs     = args.epochs,
        batch_size = args.batch_size,
    )

    print(f"\nTo use the trained model:")
    print(f"  python main.py report.pdf --checkpoint {result['checkpoint']}")


if __name__ == "__main__":
    main()
