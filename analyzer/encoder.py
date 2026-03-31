"""
encoder.py
----------
Transformer Encoder stage in the document analysis pipeline.

Takes Token IDs + attention masks (from DocumentTokenizer) and produces
sentence-level embeddings using a pretrained BERT / FinBERT model.

The [CLS] token representation from the final hidden layer is used as the
sentence embedding, following the standard BERT classification convention.

Requirements
------------
    pip install torch transformers

Default model: ProsusAI/finbert  (finance-domain BERT; ~440 MB)
Alternative:   bert-base-uncased (general-purpose;  ~440 MB)
"""

from typing import Dict

try:
    import torch
    from transformers import AutoModel
    _AVAILABLE = True
except ImportError:
    _AVAILABLE = False


DEFAULT_MODEL = "ProsusAI/finbert"

# Batch size for encoder forward passes (reduce if you hit OOM)
_ENCODE_BATCH = 16


class TransformerEncoder:
    """
    Loads a pretrained BERT-family model and encodes tokenized sentences
    into fixed-size embedding vectors.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier.  Must match the model used in
        DocumentTokenizer so that token IDs are interpreted correctly.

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
            self.model = AutoModel.from_pretrained(model_name)
        except OSError:
            raise OSError(
                f"Model '{model_name}' could not be loaded.\n"
                "Check your internet connection or specify a local path."
            )
        self.model.eval()          # inference mode — no gradient tracking needed
        self.model_name = model_name

    # ------------------------------------------------------------------
    def encode(
        self,
        input_ids: "torch.Tensor",
        attention_mask: "torch.Tensor",
    ) -> "torch.Tensor":
        """
        Run the transformer forward pass and return [CLS] embeddings.

        Parameters
        ----------
        input_ids      : LongTensor [batch, seq_len]
        attention_mask : LongTensor [batch, seq_len]

        Returns
        -------
        torch.Tensor
            Float tensor of shape [batch, hidden_size] where each row is
            the CLS-token embedding for that sentence.
        """
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        # outputs.last_hidden_state: [batch, seq_len, hidden_size]
        # Index 0 along seq_len is the [CLS] token.
        return outputs.last_hidden_state[:, 0, :]

    # ------------------------------------------------------------------
    def encode_batch(self, encoded: Dict[str, "torch.Tensor"]) -> "torch.Tensor":
        """
        Convenience wrapper: accept the dict returned by DocumentTokenizer.encode()
        and run the encoder, chunking into _ENCODE_BATCH-sized sub-batches to
        avoid out-of-memory errors on large documents.

        Parameters
        ----------
        encoded : dict
            Must contain "input_ids" and "attention_mask" tensors.

        Returns
        -------
        torch.Tensor
            Shape [n_sentences, hidden_size].
        """
        if not encoded:
            return torch.zeros(0)

        ids   = encoded["input_ids"]
        masks = encoded["attention_mask"]
        n     = ids.size(0)

        parts = []
        for start in range(0, n, _ENCODE_BATCH):
            end  = min(start + _ENCODE_BATCH, n)
            embs = self.encode(ids[start:end], masks[start:end])
            parts.append(embs)

        return torch.cat(parts, dim=0)  # [n, hidden_size]
