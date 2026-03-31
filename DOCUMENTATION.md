# Document Analyzer — Developer & User Documentation

A PyTorch / HuggingFace transformer pipeline that extracts **past milestones** and
**upcoming catalysts** from company announcement PDF files.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Pipeline Architecture](#2-pipeline-architecture)
3. [File & Module Reference](#3-file--module-reference)
4. [Dependencies](#4-dependencies)
5. [Installation](#5-installation)
6. [Running Inference](#6-running-inference)
7. [Training the Classifier](#7-training-the-classifier)
8. [Training Data — Storage & Paths](#8-training-data--storage--paths)
9. [Label Guide](#9-label-guide)
10. [CLI Reference — main.py](#10-cli-reference--mainpy)
11. [CLI Reference — train.py](#11-cli-reference--trainpy)
12. [Output Formats](#12-output-formats)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Project Overview

This tool reads a PDF company announcement (e.g., an ASX release), cleans the
text, runs each sentence through a BERT/FinBERT transformer, and classifies each
sentence into one of three categories:

| Label | Meaning | Example |
|---|---|---|
| `milestone` | Something already completed | *"Initial bench-scale testing achieved 85% recovery"* |
| `catalyst` | Something upcoming or in progress | *"The solar program will advance work on recovery pathways in Q2"* |
| `neutral` | Noise — contact info, boilerplate, addresses | *"E: info@company.com.au"* |

The app ships with a **zero-shot baseline** (works immediately, no training needed)
and supports **fine-tuning** so you can train it on your own labelled company
announcements to improve accuracy over time.

---

## 2. Pipeline Architecture

```
PDF Document (Company Release)
        │
        ▼
┌───────────────────┐
│  PDF Text         │  reader.py → DocumentReader
│  Extractor        │  PyMuPDF extracts raw text from every page
│  (PyMuPDF)        │
└────────┬──────────┘
         │ Raw text
         ▼
┌───────────────────┐
│  Text             │  preprocessor.py → TextPreprocessor
│  Preprocessor     │  Removes emails, phone numbers, addresses,
│  (clean/normalise)│  page numbers, boilerplate, noise lines
└────────┬──────────┘
         │ Clean text
         ▼
┌───────────────────┐
│  PyTorch          │  tokenizer.py → DocumentTokenizer
│  Tokenizer        │  Splits text into sentences, then encodes
│  (AutoTokenizer)  │  each sentence into Token IDs + attention mask
└────────┬──────────┘
         │ Token IDs + masks
         ▼
┌───────────────────┐
│  Transformer      │  encoder.py → TransformerEncoder
│  Encoder          │  Runs BERT / FinBERT forward pass
│  (BERT/FinBERT)   │  Returns [CLS] embedding per sentence [768-dim]
└────────┬──────────┘
         │ Sentence embeddings
         ▼
┌─────────────────────────────────────────────────┐
│              Event Classification Layer          │
│                                                  │
│  ┌────────────────────┐  ┌────────────────────┐ │
│  │ Past Milestone     │  │ Upcoming Catalyst  │ │  extractor.py → EventClassifier
│  │ Detector           │  │ Detector           │ │
│  │ (achievement verbs │  │ (future tense,     │ │
│  │  historical phras.)│  │  guidance lang.)   │ │
│  └────────────────────┘  └────────────────────┘ │
│                                                  │
│       Softmax · confidence scores per sentence   │  classifier.py → EventClassifierHead
└────────────────────┬────────────────────────────┘
                     │ Structured events
                     ▼
            ┌────────────────┐
            │ Output         │  reporter.py → print_report()
            │ Formatter      │  JSON · CSV · Timeline · Rich terminal
            └────────────────┘
```

### Inference vs Training mode

After the encoder stage the app splits into two branches:

```
                    ┌─── INFERENCE ──────────────────────────────────┐
Sentence            │  EventClassifier.classify()                     │
embeddings ─────────│  → Trained head (if checkpoint loaded)          │
                    │    OR zero-shot cosine similarity (no checkpoint)│
                    │  → Softmax confidence → Output formatter        │
                    └────────────────────────────────────────────────┘

                    ┌─── TRAINING ───────────────────────────────────┐
                    │  ModelTrainer.train()                           │
Labelled data ──────│  → DataLoader (batch · shuffle · collate)      │
(labels.json)       │  → Forward pass (encoder + classifier head)    │
                    │  → CrossEntropyLoss                            │
                    │  → loss.backward() + AdamW + lr scheduler      │
                    │  → Validation (macro F1)                       │
                    │  → torch.save() checkpoint                     │
                    │  → model.save_pretrained() (fine-tune mode)    │
                    └────────────────────────────────────────────────┘
```

---

## 3. File & Module Reference

### Top-level files

```
document-analyzer/
├── main.py                 ← Inference entry point
├── train.py                ← Training entry point
├── requirements.txt        ← Python dependencies
├── data/
│   └── labels_example.json ← 35 pre-labelled example sentences
└── analyzer/               ← Main package
    ├── __init__.py
    ├── reader.py
    ├── preprocessor.py
    ├── tokenizer.py
    ├── encoder.py
    ├── classifier.py
    ├── dataset.py
    ├── trainer.py
    ├── extractor.py
    └── reporter.py
```

---

### `main.py` — Inference Entry Point

Orchestrates the full inference pipeline end-to-end.

| Function | Purpose |
|---|---|
| `build_parser()` | Defines all CLI arguments and returns an `ArgumentParser` |
| `main()` | Runs stages 1–6: Reader → Preprocessor → Tokenizer → Encoder → EventClassifier → Reporter |

**Key behaviours:**
- Prints progress messages to `stderr` so `stdout` stays clean for piped output
- `--export-sentences` mode skips classification and writes unlabelled sentences to JSON
- `--checkpoint` loads a trained head to activate trained mode

---

### `train.py` — Training Entry Point

Orchestrates the training pipeline.

| Function | Purpose |
|---|---|
| `build_parser()` | Defines all training CLI arguments |
| `main()` | Loads tokenizer + encoder, creates `ModelTrainer`, calls `trainer.train()` |

---

### `analyzer/reader.py` — PDF Text Extractor

**Class: `DocumentReader`**

| Method | Signature | Purpose |
|---|---|---|
| `read()` | `(path: str) → (text, meta)` | Dispatches to the correct reader by file extension |
| `_read_pdf()` | `(path: str) → (text, meta)` | Extracts text using PyMuPDF (`fitz`); also attempts `page.find_tables()` for structured tables |
| `_read_docx()` | `(path: str) → (text, meta)` | Extracts paragraphs + table cells via `python-docx` |
| `_read_text()` | `(path: str) → (text, meta)` | UTF-8 read for `.txt`, `.md`, `.rst` |

`meta` dict keys: `type`, `pages` (PDF), `paragraphs` (DOCX), or `lines` (text).

Supported extensions: `.pdf`, `.docx`, `.txt`, `.md`, `.rst`

---

### `analyzer/preprocessor.py` — Text Preprocessor

**Class: `TextPreprocessor`**

| Method | Signature | Purpose |
|---|---|---|
| `clean()` | `(text: str) → str` | Runs all 8 preprocessing steps in sequence |
| `_remove_noise_lines()` | `(text: str) → str` | Drops lines matching any noise pattern |
| `is_noise_sentence()` | `(text: str) → bool` | Static method; called by EventClassifier before each classification |
| `normalize_unicode()` | `(text: str) → str` | NFC normalisation for accented characters |

**8 preprocessing steps (in order):**
1. Normalize line endings (`\r\n` → `\n`)
2. Replace unicode whitespace with regular space
3. Smart quotes and em-dashes → ASCII equivalents
4. Remove standalone page-number lines
5. Remove repeated separator characters (`----`, `====`)
6. Normalize whitespace within each line
7. Remove noise / boilerplate lines (see table below)
8. Collapse 3+ consecutive blank lines to 2

**Noise patterns removed:**

| Pattern | Examples removed |
|---|---|
| Email addresses | `info@company.com.au` |
| Contact field labels | `E: ...`, `W: ...`, `P: ...`, `F: ...`, `Ph: ...` |
| Bare URLs | `www.company.com.au`, `.com.au` domains |
| Phone/fax numbers | `08 8368 8888`, `+61 8 ...` |
| Australian postcodes | `Kent Town SA 5071`, `NSW 2000` |
| Address prefixes | `PO Box`, `Level 3`, `Suite 4`, `Unit 2` |
| ASX boilerplate | `"This announcement has been approved for release by the Board"` |
| Standalone date headers | `"4th February 2026"` |
| Symbol-only lines | Lines with fewer than 4 alphabetic characters |

---

### `analyzer/tokenizer.py` — PyTorch Tokenizer

**Class: `DocumentTokenizer`**

Default model: `ProsusAI/finbert`

| Method | Signature | Purpose |
|---|---|---|
| `__init__()` | `(model_name: str)` | Loads `AutoTokenizer` from HuggingFace Hub |
| `split_sentences()` | `(text: str) → List[str]` | Splits clean text into individual sentences; drops fragments < 10 chars |
| `encode()` | `(sentences: List[str]) → dict` | Tokenizes a list of sentences; returns `{input_ids, attention_mask}` as PyTorch tensors |

**`split_sentences()` strategy:**
1. Split on newline boundaries (handles bullets and headings)
2. Within each paragraph, split on sentence-ending punctuation followed by a capital letter or digit
3. Drop fragments shorter than 10 characters

**`encode()` output:**

| Key | Shape | dtype |
|---|---|---|
| `input_ids` | `[batch, seq_len]` | `LongTensor` |
| `attention_mask` | `[batch, seq_len]` | `LongTensor` |

Max sequence length: **512 tokens** (BERT family limit).

---

### `analyzer/encoder.py` — Transformer Encoder

**Class: `TransformerEncoder`**

Default model: `ProsusAI/finbert` (~440 MB download on first use)

| Method | Signature | Purpose |
|---|---|---|
| `__init__()` | `(model_name: str)` | Loads `AutoModel`, sets to `eval()` mode |
| `encode()` | `(input_ids, attention_mask) → Tensor` | Single forward pass; returns CLS embedding `[batch, 768]` |
| `encode_batch()` | `(encoded: dict) → Tensor` | Accepts tokenizer output dict; chunks into sub-batches of 16 to avoid OOM; returns `[n_sentences, 768]` |

**How the embedding works:**
The `[CLS]` token (index 0) in the last hidden state is used as the sentence-level
representation, following the standard BERT classification convention.

```
Input tokens:  [CLS] The company completed ... [SEP]
                ↑
       This token's hidden state = the sentence embedding
```

---

### `analyzer/classifier.py` — Classifier Head

**Constants:**

| Name | Value | Meaning |
|---|---|---|
| `LABEL_MAP` | `{"neutral": 0, "milestone": 1, "catalyst": 2}` | Text label → integer |
| `LABEL_NAMES` | `{0: "neutral", 1: "milestone", 2: "catalyst"}` | Integer → text label |
| `NUM_CLASSES` | `3` | Total output classes |

**Class: `EventClassifierHead(nn.Module)`**

Architecture: `Dropout(0.1) → Linear(hidden_size → 3)`

| Method | Signature | Purpose |
|---|---|---|
| `__init__()` | `(hidden_size, num_classes, dropout)` | Builds the linear head |
| `forward()` | `(embeddings) → logits` | Raw logits `[batch, 3]`; used during training with CrossEntropyLoss |
| `predict()` | `(embeddings) → (labels, probs)` | Applies softmax; returns predicted class index + probability per class |
| `load()` | `(checkpoint_path, hidden_size) → head` | Class method; loads a saved `.pt` checkpoint |
| `save()` | `(path: str)` | Saves state dict to file |

---

### `analyzer/dataset.py` — Training Dataset

**Class: `AnnotatedDataset(Dataset)`**

| Method | Signature | Purpose |
|---|---|---|
| `__init__()` | `(items: List[dict])` | Validates all labels at load time |
| `from_json()` | `(path: str) → dataset` | Class method; loads from a JSON file |
| `from_list()` | `(texts, labels) → dataset` | Class method; builds from parallel lists |
| `texts()` | `() → List[str]` | All sentence strings |
| `label_names()` | `() → List[str]` | All label strings |
| `label_counts()` | `() → dict` | Count per label (useful for class balance check) |
| `save_json()` | `(path: str)` | Serialises dataset back to JSON |

**Function: `build_dataloader()`**

```python
build_dataloader(dataset, tokenizer, batch_size=16, shuffle=True) → DataLoader
```

Builds a `torch.utils.data.DataLoader` with a custom `collate_fn` that tokenizes
each batch on-the-fly using `DocumentTokenizer.encode()`. Returns batches with keys:
`input_ids`, `attention_mask`, `labels`.

**Function: `export_sentences_for_labelling()`**

```python
export_sentences_for_labelling(sentences: List[str], path: str)
```

Writes an unlabelled JSON file with empty `"label"` fields for manual annotation.

---

### `analyzer/trainer.py` — Training Loop

**Class: `ModelTrainer`**

| Parameter | Default | Meaning |
|---|---|---|
| `encoder` | — | `TransformerEncoder` instance |
| `tokenizer` | — | `DocumentTokenizer` instance |
| `output_dir` | `"model_output"` | Where to save checkpoints |
| `freeze_encoder` | `True` | Only train the head (fast); set False to fine-tune the full encoder |
| `lr` | `2e-5` | AdamW learning rate |
| `dropout` | `0.1` | Dropout inside the classifier head |

| Method | Purpose |
|---|---|
| `train()` | Full training loop — see diagram below |
| `_evaluate()` | Computes macro-F1 (or accuracy if scikit-learn not installed) |

**Training loop per epoch:**

```
for each batch in DataLoader:
    1. optimizer.zero_grad()
    2. embeddings = encoder.encode(input_ids, attention_mask)   ← Forward pass
    3. logits     = head(embeddings)                            ← Classifier head
    4. loss       = CrossEntropyLoss(logits, labels)            ← Loss computation
    5. loss.backward()                                          ← Backward pass
    6. clip_grad_norm_(params, max_norm=1.0)                    ← Gradient clipping
    7. optimizer.step()   (AdamW)                               ← Weight update
    8. scheduler.step()   (LinearLR decay)                      ← LR schedule

After each epoch:
    - Compute macro-F1 on validation set
    - If F1 improved → torch.save(head.state_dict(), checkpoint)

After all epochs:
    - If freeze_encoder=False → model.save_pretrained(encoder_dir)
    - Print classification report (neutral / milestone / catalyst)
    - Save training_history.json
```

**Output files (in `model_output/`):**

| File | Contents |
|---|---|
| `classifier_head.pt` | Best checkpoint (state dict of the linear head) |
| `training_history.json` | Per-epoch loss and val_f1 |
| `encoder/` | Fine-tuned encoder weights (only when `--fine-tune` is used) |

---

### `analyzer/extractor.py` — Event Classifier

**Class: `EventClassifier`**

| Parameter | Default | Meaning |
|---|---|---|
| `tokenizer` | — | Used to encode anchor phrases |
| `encoder` | — | Used to embed anchor phrases |
| `threshold` | `0.52` | Minimum softmax probability to assign a label |
| `checkpoint` | `None` | Path to `classifier_head.pt`; activates trained mode |

| Method | Purpose |
|---|---|
| `classify()` | Main method; runs section pass then sentence pass; returns `ExtractionResult` |
| `_section_pass()` | Regex-based pass; harvests items under recognised section headings (e.g. "Past Milestones", "Upcoming Catalysts") with 100% confidence |
| `_detect_heading()` | Returns category name if a line is a recognised section heading |
| `_classify_trained()` | Uses loaded `EventClassifierHead.predict()` → softmax probs |
| `_classify_zero_shot()` | Uses cosine similarity to anchor phrases + regex → softmax |

**Two operating modes:**

| Mode | Activated by | How it works |
|---|---|---|
| **Trained** | `--checkpoint model_output/classifier_head.pt` | Embedding → linear head → softmax → label + confidence |
| **Zero-shot** | No checkpoint (default) | Embedding → cosine similarity to anchor phrases + regex patterns → softmax → label |

**Zero-shot scoring formula:**

```
combined_score(class) = 0.7 × mean_cosine_similarity(embedding, anchors)
                      + 0.3 × regex_match_signal (0 or 1)

[milestone_score, catalyst_score] → softmax → [m_prob, c_prob]

Label assigned if:
  - max(m_raw_cosine, c_raw_cosine) > 0.42   (neutrality gate)
  - winning_prob > threshold (default 0.52)
```

**`ExtractionResult` dataclass:**

| Field | Type | Contents |
|---|---|---|
| `milestones` | `List[str]` | Classified milestone sentences |
| `catalysts` | `List[str]` | Classified catalyst sentences |
| `milestone_scores` | `List[float]` | Confidence per milestone (0–1) |
| `catalyst_scores` | `List[float]` | Confidence per catalyst (0–1) |
| `mode` | `str` | `"trained"` or `"zero-shot"` |

---

### `analyzer/reporter.py` — Output Formatter

**Function: `print_report()`**

```python
print_report(path, meta, result, output_json, output_csv, output_timeline)
```

Priority order: JSON → CSV → Timeline → Rich terminal → plain text fallback.

| Internal function | Output format |
|---|---|
| `_print_json()` | JSON with file, meta, milestones+scores, catalysts+scores, mode |
| `_print_csv()` | CSV rows: `category, text` |
| `_print_timeline()` | Events sorted by extracted calendar reference (Q/H/year) |
| `_print_rich()` | Coloured Rich terminal output (requires `rich` package) |
| `_print_plain()` | Plain ASCII fallback |

**Timeline sorting — `_extract_sort_key()` and `_date_label()`:**
- Extracts `Q1 2025`, `H2 2026`, `2025` from event text
- Uses extracted date to sort events chronologically
- Undated events sort to the end

---

### `data/labels_example.json` — Example Training Data

35 pre-labelled sentences covering all three categories. Use this as a starting
template and replace / extend with sentences from your own PDFs.

---

## 4. Dependencies

| Package | Version | Purpose |
|---|---|---|
| `PyMuPDF` | `>=1.23.0` | PDF text extraction (`import fitz`). High-fidelity extraction with reading-order preservation. Also supports `find_tables()` for structured table extraction. |
| `python-docx` | `>=1.1.0` | Word document (`.docx`) extraction. Reads paragraphs and table cells. |
| `rich` | `>=13.0.0` | Optional. Coloured terminal output with panels and tables. Falls back gracefully to plain text if not installed. |
| `torch` | `>=2.0.0` | PyTorch deep learning framework. Used for tensor operations, the classifier head (`nn.Module`), training loop, and all softmax/cosine similarity operations. |
| `transformers` | `>=4.35.0` | HuggingFace Transformers library. Provides `AutoTokenizer` (subword tokenisation) and `AutoModel` (BERT/FinBERT forward pass). Downloads pretrained models from HuggingFace Hub. |
| `scikit-learn` | `>=1.3.0` | Optional but recommended. Used for `f1_score()` and `classification_report()` during training validation. Falls back to simple accuracy if not installed. |

### Pre-trained models (downloaded automatically on first use)

| Model ID | Size | Best for |
|---|---|---|
| `ProsusAI/finbert` | ~440 MB | **Default.** Finance-domain BERT fine-tuned on financial texts. Best accuracy for company announcements. |
| `bert-base-uncased` | ~440 MB | General-purpose BERT. Good alternative if FinBERT is slow to download. |
| `distilbert-base-uncased` | ~250 MB | Smaller and faster. Lower accuracy but useful for quick testing. |

---

## 5. Installation

### Prerequisites

- Python 3.9 or later
- Internet connection (first run downloads the model, ~440 MB)

### Install steps

```bash
# Clone or navigate to the project directory
cd document-analyzer

# Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# Install all dependencies
pip install -r requirements.txt
```

### Verify installation

```bash
python -c "import fitz, torch, transformers; print('OK')"
```

---

## 6. Running Inference

### Basic usage (Rich terminal output)

```bash
python main.py report.pdf
```

### Output as JSON

```bash
python main.py report.pdf --json
```

### Output as CSV

```bash
python main.py report.pdf --csv
```

### Output as chronological timeline

```bash
python main.py report.pdf --timeline
```

### Use a trained classifier checkpoint

```bash
python main.py report.pdf --checkpoint model_output/classifier_head.pt
```

### Debug mode (see preprocessed text + sentence count)

```bash
python main.py report.pdf --debug
```

### Use a lighter model

```bash
python main.py report.pdf --model bert-base-uncased
```

### Stricter confidence threshold (fewer but more precise results)

```bash
python main.py report.pdf --threshold 0.65
```

---

## 7. Training the Classifier

Training improves extraction quality, especially for domain-specific language in
your company announcements. You need **labelled sentences** — sentences tagged as
`milestone`, `catalyst`, or `neutral`.

### Step-by-step training workflow

#### Step 1 — Export sentences from your PDFs

Run this on every PDF you want to use as training data:

```bash
python main.py announcement1.pdf --export-sentences data/ann1_sentences.json
python main.py announcement2.pdf --export-sentences data/ann2_sentences.json
```

This creates JSON files like:

```json
[
  {"text": "IONSolv Performance Demonstrated: laboratory testing achieved", "label": ""},
  {"text": "The solar program will advance work on recovery pathways", "label": ""},
  {"text": "E: info@company.com.au", "label": ""},
  ...
]
```

#### Step 2 — Label the sentences

Open the JSON file in any text editor and fill in each `"label"` field:

```json
[
  {"text": "IONSolv Performance Demonstrated: laboratory testing achieved", "label": "milestone"},
  {"text": "The solar program will advance work on recovery pathways", "label": "catalyst"},
  {"text": "E: info@company.com.au", "label": "neutral"},
  ...
]
```

**Tips:**
- Aim for at least **30–50 examples per class** before training
- Keep a roughly balanced split across the three classes
- Use `data/labels_example.json` as a reference for how to label

Save your labelled data as, for example:
- `data/labels_train.json` — training set (80% of your data)
- `data/labels_val.json` — validation set (20% of your data)

#### Step 3 — Train (head only — fast, recommended first)

```bash
python train.py --train data/labels_train.json --val data/labels_val.json
```

Training output example:

```
Loading tokenizer (ProsusAI/finbert) ...
Loading encoder  (ProsusAI/finbert) ...

Training set : 120 sentences  {'milestone': 42, 'catalyst': 38, 'neutral': 40}
Validation   : 30 sentences   {'milestone': 11, 'catalyst': 10, 'neutral': 9}
Epochs       : 5   batch=16   lr=2e-05
Freeze enc.  : True

  Epoch 1/5  loss=1.0823  val_f1=0.6120
  Epoch 2/5  loss=0.7341  val_f1=0.7854  [checkpoint saved]
  Epoch 3/5  loss=0.5102  val_f1=0.8210  [checkpoint saved]
  Epoch 4/5  loss=0.3874  val_f1=0.8350  [checkpoint saved]
  Epoch 5/5  loss=0.3021  val_f1=0.8401  [checkpoint saved]

Training complete.
  Best val_F1   : 0.8401
  Checkpoint    : model_output/classifier_head.pt
```

#### Step 4 — Run inference with your trained model

```bash
python main.py report.pdf --checkpoint model_output/classifier_head.pt
```

#### Step 5 (optional) — Fine-tune the full encoder

Once you have 500+ labelled examples, full fine-tuning can further improve accuracy:

```bash
python train.py \
  --train data/labels_train.json \
  --val   data/labels_val.json \
  --fine-tune \
  --epochs 3 \
  --lr 1e-5
```

This saves a full fine-tuned encoder to `model_output/encoder/`. Use it with:

```bash
python main.py report.pdf \
  --model model_output/encoder \
  --checkpoint model_output/classifier_head.pt
```

#### Iterative improvement loop

```
Run inference → find wrong classifications → label them → retrain → repeat
```

Every time you find the model misclassifying sentences, add those sentences to your
training data with correct labels and run `train.py` again.

---

## 8. Training Data — Storage & Paths

All files related to training data live under the `data/` directory at the project
root. Below is the full picture of every path involved — where data comes from,
where it is stored, and where the trained model is saved after training.

### Complete directory layout

```
document-analyzer/                     ← project root
│
├── data/                              ← ALL training data lives here
│   ├── labels_example.json            ← 35 pre-labelled sentences (ships with the repo)
│   ├── labels_train.json              ← your training set  (you create this)
│   ├── labels_val.json                ← your validation set (you create this, optional)
│   └── <company>_sentences.json       ← raw unlabelled exports, one per PDF
│
├── model_output/                      ← created automatically by train.py
│   ├── classifier_head.pt             ← best checkpoint (PyTorch state dict)
│   ├── training_history.json          ← loss + val_f1 per epoch
│   └── encoder/                       ← only created when --fine-tune is used
│       ├── config.json
│       ├── tokenizer_config.json
│       ├── vocab.txt
│       └── pytorch_model.bin          ← full fine-tuned encoder weights
│
├── main.py
├── train.py
└── ...
```

---

### File-by-file explanation

#### `data/labels_example.json` — Pre-built example data

**Path:** `data/labels_example.json`  
**Created by:** ships with the repository  
**Purpose:** 35 hand-labelled sentences (10 milestones, 10 catalysts, 15 neutral)
covering common patterns in ASX company announcements. Use this as a reference
when labelling your own data, or merge it into your training set.

**Format:**
```json
[
  {"text": "IONSolv Performance Demonstrated: Initial bench-scale laboratory testing achieved", "label": "milestone"},
  {"text": "The solar program will advance work on recovery pathways for silver", "label": "catalyst"},
  {"text": "E: info@company.com.au", "label": "neutral"}
]
```

Each record has exactly two fields:

| Field | Type | Valid values |
|---|---|---|
| `text` | string | The raw sentence extracted from the PDF |
| `label` | string | `"milestone"`, `"catalyst"`, or `"neutral"` |

---

#### `data/<name>_sentences.json` — Raw unlabelled export

**Path:** `data/<any_name>.json` — you choose the filename  
**Created by:** `python main.py report.pdf --export-sentences data/ann1_sentences.json`  
**Purpose:** Contains every sentence the tokenizer detected in a PDF, with an
empty `"label"` field ready for you to fill in.

```json
[
  {"text": "IONSolv Performance Demonstrated: Initial bench-scale laboratory testing achieved", "label": ""},
  {"text": "The solar program will advance work on recovery pathways", "label": ""},
  {"text": "E: info@company.com.au", "label": ""},
  ...
]
```

After filling in the labels, save the file as `data/labels_train.json` (or any
name you prefer) and pass it to `train.py`.

---

#### `data/labels_train.json` — Training set

**Path:** `data/labels_train.json` (convention; any path is accepted by `--train`)  
**Created by:** you, by labelling the exported sentences  
**Used by:** `python train.py --train data/labels_train.json`  
**Recommended size:** 80% of your total labelled sentences

---

#### `data/labels_val.json` — Validation set

**Path:** `data/labels_val.json` (convention; any path is accepted by `--val`)  
**Created by:** you, by splitting your labelled data  
**Used by:** `python train.py --train data/labels_train.json --val data/labels_val.json`  
**Recommended size:** 20% of your total labelled sentences  
**Purpose:** Used after each epoch to compute macro-F1 and decide whether to save
a new checkpoint. Without this, a checkpoint is saved at every epoch.

---

#### `model_output/classifier_head.pt` — Trained model checkpoint

**Path:** `model_output/classifier_head.pt`  
**Created by:** `train.py` automatically at the end of each epoch that improves
validation F1 (or every epoch if no validation set is provided)  
**Format:** PyTorch state dict (`torch.save(head.state_dict(), path)`)  
**Size:** very small — only the linear head weights (~12 KB for a 3-class head on
a 768-dim BERT embedding)  
**Used by:** `python main.py report.pdf --checkpoint model_output/classifier_head.pt`

---

#### `model_output/training_history.json` — Training log

**Path:** `model_output/training_history.json`  
**Created by:** `train.py` at the end of training  
**Purpose:** Records loss and validation F1 for every epoch so you can track
improvement over multiple training runs.

```json
[
  {"epoch": 1, "loss": 1.0823, "val_f1": 0.6120},
  {"epoch": 2, "loss": 0.7341, "val_f1": 0.7854},
  {"epoch": 3, "loss": 0.5102, "val_f1": 0.8210}
]
```

---

#### `model_output/encoder/` — Fine-tuned encoder (optional)

**Path:** `model_output/encoder/`  
**Created by:** `python train.py --train data/labels_train.json --fine-tune`  
**Purpose:** Full BERT/FinBERT encoder weights after end-to-end fine-tuning.
Only created when `--fine-tune` flag is used. Significantly larger than the
classifier head (~440 MB).  
**Used by:** `python main.py report.pdf --model model_output/encoder --checkpoint model_output/classifier_head.pt`

---

### Where data flows through the code

```
PDF file
  │
  │  main.py --export-sentences
  ▼
data/<name>_sentences.json        ← unlabelled (label field = "")
  │
  │  you fill in labels manually
  ▼
data/labels_train.json            ← labelled training set
data/labels_val.json              ← labelled validation set
  │
  │  train.py reads via AnnotatedDataset.from_json()
  │  analyzer/dataset.py
  ▼
DataLoader (batches of 16 sentences)
  │
  │  forward pass through encoder + classifier head
  │  CrossEntropyLoss → loss.backward() → AdamW
  ▼
model_output/classifier_head.pt   ← saved when val_f1 improves
model_output/training_history.json
model_output/encoder/             ← only with --fine-tune
  │
  │  main.py --checkpoint model_output/classifier_head.pt
  ▼
Inference output (terminal / JSON / CSV / timeline)
```

---

### Recommended folder naming convention

When working with multiple companies or announcement dates, a clear naming
convention avoids confusion:

```
data/
├── labels_example.json
│
├── ion_2026_02_sentences.json     ← unlabelled export from ION Feb 2026 PDF
├── ion_2026_02_labelled.json      ← after you labelled it
│
├── rml_2025_q4_sentences.json
├── rml_2025_q4_labelled.json
│
├── labels_train.json              ← combined training set (all companies)
└── labels_val.json                ← combined validation set
```

To combine multiple labelled files into one:

```bash
# Windows PowerShell
Get-Content data\*_labelled.json | python -c "
import json, sys
data = []
for line in sys.stdin:
    try: data.extend(json.loads(line))
    except: pass
print(json.dumps(data, indent=2))
" > data/labels_train.json
```

---

## 9. Label Guide

### `milestone` — Completed achievements

The sentence describes something that has **already happened**.

**Signal words:** `achieved`, `completed`, `delivered`, `launched`, `closed`,
`signed`, `deployed`, `shipped`, `demonstrated`, `reached`, `was`, `has been`

**Examples:**
```
✔ "Initial bench-scale laboratory testing achieved"
✔ "Screening has achieved greater than 85% recovery"
✔ "The company completed the acquisition and integration"
✔ "Revenue grew 15% year-on-year"
✔ "The agreement was signed and the new facility was established"
```

### `catalyst` — Upcoming events / in-progress drivers

The sentence describes something **planned, upcoming, in progress, or expected**.

**Signal words:** `will`, `expects`, `anticipates`, `plan`, `upcoming`, `next stage`,
`has commenced`, `advancing`, `forecast`, `guidance`, `scheduled`, `outlook`

**Examples:**
```
✔ "The solar program will advance work on recovery pathways for silver"
✔ "PV Application Advancing: Testing on end-of-life solar panel materials has commenced"
✔ "Next Stage IONSolv Focus: program will commence next phase of development"
✔ "Management expects to deliver results in Q2 2026"
✔ "Phase 2 trials are scheduled for commencement in Q3"
```

### `neutral` — Noise, boilerplate, contact info

Everything that should **not** appear in the output.

**Examples:**
```
✘ "E: info@company.com.au"          ← email
✘ "P: 08 8368 8888"                 ← phone number
✘ "Kent Town SA 5071"               ← address
✘ "4th February 2026"               ← document date header
✘ "ASX Announcement"                ← document title
✘ "This announcement has been approved for release by the Board"  ← legal boilerplate
✘ "For further information please contact"  ← contact prompt
✘ "IONSolv Silver Extraction Results"  ← section title with no content
```

---

## 10. CLI Reference — main.py

```
python main.py <file> [options]
```

### Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `file` | positional | — | Path to the PDF, DOCX, or TXT file to analyse |

### Output format (mutually exclusive)

| Flag | Description |
|---|---|
| `--json` | Output as machine-readable JSON |
| `--csv` | Output as CSV with columns `category, text` |
| `--timeline` | Output as chronological event timeline |
| `--export-sentences PATH` | Export all detected sentences to an unlabelled JSON file for annotation |

### Model options

| Flag | Default | Description |
|---|---|---|
| `--model HF_MODEL` | `ProsusAI/finbert` | HuggingFace model ID for tokenizer and encoder |
| `--checkpoint PATH` | None | Path to `classifier_head.pt`; activates trained mode |
| `--threshold FLOAT` | `0.52` | Minimum softmax confidence to classify a sentence (raise for precision, lower for recall) |

### Debug

| Flag | Description |
|---|---|
| `--debug` | Print preprocessed text (first 3000 chars) and sentence count to stderr |

---

## 11. CLI Reference — train.py

```
python train.py --train <path> [options]
```

### Required

| Flag | Description |
|---|---|
| `--train PATH` | Path to labelled training JSON file |

### Optional

| Flag | Default | Description |
|---|---|---|
| `--val PATH` | None | Path to labelled validation JSON file |
| `--epochs N` | `5` | Number of training epochs |
| `--batch-size N` | `16` | Sentences per batch |
| `--lr FLOAT` | `2e-5` | AdamW learning rate |
| `--dropout FLOAT` | `0.1` | Dropout inside the classifier head |
| `--model HF_MODEL` | `ProsusAI/finbert` | HuggingFace model for tokenizer and encoder |
| `--fine-tune` | off | Fine-tune the full encoder (not just the head) |
| `--output-dir DIR` | `model_output` | Directory for checkpoints and saved model |

---

## 12. Output Formats

### Rich terminal (default)

```
Document Analysis  report.pdf

Past Milestones (3)
  • IONSolv Performance Demonstrated: Initial bench-scale laboratory testing achieved
  • Initial bench-scale laboratory screening has achieved greater than 85%
  • The laboratory work completed to date was undertaken as an early-stage screening

Upcoming Catalysts (4)
  • Next Stage IONSolv Focus: The solar panel program will advance work on recovery pathways
  • PV Application Advancing: Testing on mechanically prepared end-of-life solar panel materials has commenced
  • Advancing Solar Panel Recycling and Critical Minerals Opportunity
  • The company expects to deliver phase 2 results in Q2 2026
```

### JSON (`--json`)

```json
{
  "file": "report.pdf",
  "meta": {"type": "PDF", "pages": 4},
  "mode": "trained",
  "milestones": ["IONSolv Performance Demonstrated..."],
  "milestone_scores": [0.921],
  "catalysts": ["The solar panel program will advance..."],
  "catalyst_scores": [0.887]
}
```

### CSV (`--csv`)

```
category,text
milestone,IONSolv Performance Demonstrated: Initial bench-scale laboratory testing achieved
catalyst,The solar panel program will advance work on recovery pathways
```

### Timeline (`--timeline`)

```
Event Timeline  report.pdf

  Date            Category   Event
  Q2 2026         Catalyst   The company expects to deliver phase 2 results in Q2 2026
  Undated         Milestone  IONSolv Performance Demonstrated: laboratory testing achieved
  Undated         Catalyst   The solar panel program will advance work on recovery pathways
```

---

## 13. Troubleshooting

### Model not downloading

```
OSError: Model 'ProsusAI/finbert' could not be loaded.
```

- Check your internet connection
- Try a lighter model: `--model bert-base-uncased`
- If behind a proxy: set `HTTPS_PROXY` environment variable

### Too many results (noise in output)

- Lower the threshold to filter more aggressively: `--threshold 0.65`
- Add more `neutral` examples to your training data
- Retrain: `python train.py --train data/labels_train.json`

### Too few results (missing real milestones/catalysts)

- Lower the threshold: `--threshold 0.45`
- Add more labelled examples for the missing category
- Retrain

### Out of memory (OOM) error

- The encoder processes 16 sentences at a time by default. If you have a machine
  with limited RAM, reduce this by editing `_ENCODE_BATCH = 16` in `analyzer/encoder.py`
- Use a smaller model: `--model distilbert-base-uncased`

### Windows encoding error on terminal

The reporter automatically wraps `stdout` in a UTF-8 stream on Windows. If you
still see encoding errors, run: `set PYTHONIOENCODING=utf-8` before `python main.py ...`

### Training: `Unknown labels in dataset`

All entries in your JSON file must have a `"label"` of exactly `"neutral"`,
`"milestone"`, or `"catalyst"` (case-sensitive, no spaces). Empty `""` labels
are not valid — fill them all in before training.
