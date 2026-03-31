"""
classifier.py
-------------
PyTorch classifier head for the Event Classification Layer.

A lightweight linear head is added on top of BERT/FinBERT sentence embeddings
to produce per-sentence class logits.  The head is trained separately from the
encoder (feature-extraction mode) or jointly (fine-tuning mode).

Label scheme
------------
  0 = neutral   (noise, boilerplate, contact info, irrelevant text)
  1 = milestone (completed achievement, past event)
  2 = catalyst  (upcoming event, guidance, future-tense catalyst)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Tuple


# ---------------------------------------------------------------------------
# Label scheme (shared by training and inference)
# ---------------------------------------------------------------------------

LABEL_MAP: dict = {
    "neutral":   0,
    "milestone": 1,
    "catalyst":  2,
}

LABEL_NAMES: dict = {v: k for k, v in LABEL_MAP.items()}
NUM_CLASSES: int  = len(LABEL_MAP)


# ---------------------------------------------------------------------------
# Classifier head
# ---------------------------------------------------------------------------

class EventClassifierHead(nn.Module):
    """
    Linear classifier head on top of transformer sentence embeddings.

    Architecture
    ------------
      Dropout → Linear(hidden_size, num_classes)

    During training: raw logits are returned (CrossEntropyLoss applies softmax
    internally for numerical stability).

    During inference: softmax is applied to convert logits to confidence
    probabilities per class.

    Parameters
    ----------
    hidden_size : int
        Dimension of the encoder's CLS embedding (e.g. 768 for BERT-base).
    num_classes : int
        Number of output classes (default: 3 — neutral, milestone, catalyst).
    dropout : float
        Dropout probability applied before the linear layer (default: 0.1).
    """

    def __init__(
        self,
        hidden_size: int,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        embeddings : FloatTensor [batch, hidden_size]

        Returns
        -------
        logits : FloatTensor [batch, num_classes]
        """
        return self.classifier(self.dropout(embeddings))

    # ------------------------------------------------------------------
    def predict(
        self,
        embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run inference and return predicted labels + confidence probabilities.

        Parameters
        ----------
        embeddings : FloatTensor [batch, hidden_size]

        Returns
        -------
        labels : LongTensor [batch]   — predicted class index
        probs  : FloatTensor [batch, num_classes] — softmax probabilities
        """
        with torch.no_grad():
            logits = self.forward(embeddings)
            probs  = F.softmax(logits, dim=-1)
            labels = probs.argmax(dim=-1)
        return labels, probs

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, checkpoint_path: str, hidden_size: int) -> "EventClassifierHead":
        """Load a saved checkpoint into a new head instance."""
        head = cls(hidden_size)
        state = torch.load(checkpoint_path, map_location="cpu")
        head.load_state_dict(state)
        head.eval()
        return head

    def save(self, path: str) -> None:
        """Save the head's state dict to *path*."""
        torch.save(self.state_dict(), path)
