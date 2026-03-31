#!/usr/bin/env python3
"""
Document Analyzer — Inference
==============================
Extracts past milestones and upcoming catalysts from PDF company releases
using a PyTorch / HuggingFace transformer pipeline.

Pipeline (Inference branch)
----------------------------
  PDF Document (Company Release)
    → PDF Text Extractor     (PyMuPDF)
    → Text Preprocessor      (clean / normalise / remove noise)
    → PyTorch Tokenizer      (AutoTokenizer → Token IDs + attention masks)
    → Transformer Encoder    (BERT / FinBERT → sentence embeddings)
    → Event Classifiers      (Past Milestone head + Upcoming Catalyst head
                               → Softmax confidence scores per sentence)
    → Output Formatter       (JSON | CSV | Timeline | Rich terminal)

Training
--------
Use train.py to fine-tune the classifier on your own labelled data:
    python main.py report.pdf --export-sentences data/to_label.json
    # ... fill in labels in to_label.json ...
    python train.py --train data/to_label.json
    python main.py report.pdf --checkpoint model_output/classifier_head.pt

Usage
-----
    python main.py report.pdf
    python main.py report.pdf --json
    python main.py report.pdf --csv
    python main.py report.pdf --timeline
    python main.py report.pdf --checkpoint model_output/classifier_head.pt
    python main.py report.pdf --export-sentences data/to_label.json
    python main.py report.pdf --model bert-base-uncased --threshold 0.55
"""

import argparse
import sys
from pathlib import Path

from analyzer.reader import DocumentReader
from analyzer.preprocessor import TextPreprocessor
from analyzer.tokenizer import DocumentTokenizer
from analyzer.encoder import TransformerEncoder
from analyzer.extractor import EventClassifier
from analyzer.reporter import print_report
from analyzer.dataset import export_sentences_for_labelling


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="document-analyzer",
        description=(
            "Extract past milestones and upcoming catalysts from PDF announcements "
            "using a PyTorch / HuggingFace transformer pipeline."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python main.py report.pdf
  python main.py report.pdf --json
  python main.py report.pdf --csv
  python main.py report.pdf --timeline
  python main.py report.pdf --checkpoint model_output/classifier_head.pt
  python main.py report.pdf --export-sentences data/to_label.json
  python main.py report.pdf --model bert-base-uncased
""",
    )

    parser.add_argument("file", help="Path to the PDF (or DOCX / TXT) to analyse")

    # Output format (mutually exclusive)
    out_group = parser.add_mutually_exclusive_group()
    out_group.add_argument("--json",     action="store_true", help="Output as JSON")
    out_group.add_argument("--csv",      action="store_true", help="Output as CSV (category, text)")
    out_group.add_argument("--timeline", action="store_true", help="Output as chronological timeline")
    out_group.add_argument(
        "--export-sentences", metavar="OUTPUT_JSON",
        help=(
            "Export all detected sentences as an unlabelled JSON file for manual annotation. "
            "Use this to create training data for train.py."
        ),
    )

    # Model / inference options
    parser.add_argument(
        "--model", default="ProsusAI/finbert", metavar="HF_MODEL",
        help="HuggingFace model ID (default: ProsusAI/finbert)",
    )
    parser.add_argument(
        "--checkpoint", default=None, metavar="PATH",
        help=(
            "Path to a trained classifier_head.pt checkpoint. "
            "Activates trained mode; omit to use zero-shot mode."
        ),
    )
    parser.add_argument(
        "--threshold", type=float, default=0.52, metavar="FLOAT",
        help="Minimum softmax confidence to classify a sentence (default: 0.52)",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Print preprocessed text and sentence count to stderr before output",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"Error: file not found — {path}", file=sys.stderr)
        sys.exit(1)

    # ── Stage 1: PDF Text Extractor ───────────────────────────────────
    reader = DocumentReader()
    try:
        raw_text, meta = reader.read(str(path))
    except (ImportError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Error reading document: {exc}", file=sys.stderr)
        sys.exit(1)

    # ── Stage 2: Text Preprocessor ────────────────────────────────────
    preprocessor = TextPreprocessor()
    clean_text   = preprocessor.clean(raw_text)

    # ── Stage 3: PyTorch Tokenizer ────────────────────────────────────
    print(f"Loading tokenizer ({args.model}) …", file=sys.stderr)
    try:
        tokenizer = DocumentTokenizer(model_name=args.model)
    except (ImportError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    sentences = tokenizer.split_sentences(clean_text)

    # ── Export-sentences mode (for annotation / training data creation) ─
    if args.export_sentences:
        export_sentences_for_labelling(sentences, args.export_sentences)
        return

    encoded = tokenizer.encode(sentences)

    if args.debug:
        print("=" * 60, file=sys.stderr)
        print("PREPROCESSED TEXT (first 3000 chars)", file=sys.stderr)
        print("=" * 60, file=sys.stderr)
        print(clean_text[:3000], file=sys.stderr)
        print(f"\nSentences detected: {len(sentences)}", file=sys.stderr)
        print("=" * 60 + "\n", file=sys.stderr)

    # ── Stage 4: Transformer Encoder ──────────────────────────────────
    print(f"Loading encoder  ({args.model}) …", file=sys.stderr)
    try:
        encoder = TransformerEncoder(model_name=args.model)
    except (ImportError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    embeddings = encoder.encode_batch(encoded)

    # ── Stage 5: Event Classification ─────────────────────────────────
    print("Classifying events …", file=sys.stderr)
    classifier = EventClassifier(
        tokenizer  = tokenizer,
        encoder    = encoder,
        threshold  = args.threshold,
        checkpoint = args.checkpoint,
    )
    result = classifier.classify(sentences, embeddings, raw_text=clean_text)

    # ── Stage 6: Output Formatter ──────────────────────────────────────
    print_report(
        str(path),
        meta,
        result,
        output_json     = args.json,
        output_csv      = args.csv,
        output_timeline = args.timeline,
    )


if __name__ == "__main__":
    main()
