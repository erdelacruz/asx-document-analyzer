"""
tokenizer.py
------------
PyTorch Tokenizer stage in the document analysis pipeline.

Wraps HuggingFace AutoTokenizer to produce:
  - Sentence-split text from clean document text
  - Token IDs (input_ids) as PyTorch tensors
  - Attention masks as PyTorch tensors

These outputs feed directly into the Transformer Encoder stage.

Requirements
------------
    pip install torch transformers

Default model: ProsusAI/finbert  (finance-domain BERT)
Alternative:   bert-base-uncased (general-purpose, smaller download)
"""

import re
from typing import Dict, List

try:
    import torch
    from transformers import AutoTokenizer
    _AVAILABLE = True
except ImportError:
    _AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL  = "ProsusAI/finbert"
MAX_SEQ_LENGTH = 512  # BERT family maximum

# Sentence boundary: punctuation followed by whitespace + capital letter or digit
_SENT_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z\d"])')


class DocumentTokenizer:
    """
    Splits clean text into sentences and encodes them as PyTorch tensors.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier. Must match the model used in
        TransformerEncoder so that vocabulary is consistent.

    Raises
    ------
    ImportError  -- if torch or transformers are not installed
    OSError      -- if the model cannot be downloaded / found locally
    """

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        if not _AVAILABLE:
            raise ImportError(
                "torch and transformers are required.\n"
                "Install with: pip install torch transformers"
            )
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        except OSError:
            raise OSError(
                f"Model '{model_name}' could not be loaded.\n"
                "Check your internet connection or specify a local path."
            )
        self.model_name = model_name

    # ------------------------------------------------------------------
    def split_sentences(self, text: str) -> List[str]:
        """
        Split preprocessed text into individual sentences.

        Strategy:
          1. Split on newline boundaries (handles bullet points, headings).
          2. Within each paragraph, split on sentence-ending punctuation
             followed by a capital letter or digit.
          3. Drop fragments shorter than 10 characters (noise).

        Returns
        -------
        List[str]
            Sentence strings ready for encoding.
        """
        sentences: List[str] = []
        for para in text.split("\n"):
            para = para.strip()
            if not para or len(para) < 10:
                continue
            parts = _SENT_BOUNDARY.split(para)
            for part in parts:
                part = part.strip()
                if part and len(part) >= 10:
                    sentences.append(part)
        return sentences

    # ------------------------------------------------------------------
    def encode(self, sentences: List[str]) -> Dict[str, "torch.Tensor"]:
        """
        Tokenize a list of sentences into subword tokens.

        Applies padding and truncation so all sentences in the batch share
        the same sequence length.  Returns PyTorch tensors.

        Parameters
        ----------
        sentences : List[str]
            Output of split_sentences() or any list of text strings.

        Returns
        -------
        dict with keys:
          "input_ids"      : LongTensor  [batch, seq_len]
          "attention_mask" : LongTensor  [batch, seq_len]
        """
        if not sentences:
            return {}

        encoding = self.tokenizer(
            sentences,
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
        }
