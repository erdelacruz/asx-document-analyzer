"""
nlp_engine.py
-------------
NLP Engine stage in the document analysis pipeline.

Wraps a spaCy language model to provide:
  - Sentence boundary detection
  - Tokenization
  - Part-of-speech (POS) tagging
  - Dependency parsing

The processed spaCy Doc object is passed to the Event Classification layer
so that classifiers can use linguistic features (POS tags, lemmas, dependency
relations) in addition to surface-level regex patterns.

Requirements
------------
    pip install spacy
    python -m spacy download en_core_web_sm

Supported models (pass as ``model`` argument):
    en_core_web_sm   -- small, fast (default)
    en_core_web_md   -- medium, better accuracy
    en_core_web_lg   -- large, best accuracy
    en_core_web_trf  -- transformer-based, highest accuracy (needs GPU)
"""

from typing import List

try:
    import spacy
    from spacy.tokens import Doc, Span
    _SPACY_AVAILABLE = True
except ImportError:
    _SPACY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "en_core_web_sm"

# spaCy imposes a max_length guard; we truncate rather than crash on huge docs.
_MAX_CHARS = 500_000


class NLPEngine:
    """
    Loads a spaCy pipeline and processes clean text into a Doc object.

    Parameters
    ----------
    model : str
        Name of the spaCy model to load (default: ``en_core_web_sm``).

    Raises
    ------
    ImportError
        If spaCy is not installed.
    OSError
        If the requested spaCy model is not downloaded.
    """

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        if not _SPACY_AVAILABLE:
            raise ImportError(
                "spaCy is required for NLP processing.\n"
                "Install with:\n"
                "    pip install spacy\n"
                "    python -m spacy download en_core_web_sm"
            )
        try:
            self.nlp = spacy.load(model)
        except OSError:
            raise OSError(
                f"spaCy model '{model}' is not installed.\n"
                f"Download it with:\n"
                f"    python -m spacy download {model}"
            )
        self.model_name = model

    # ------------------------------------------------------------------
    def process(self, text: str) -> "Doc":
        """
        Run the full spaCy pipeline on *text*.

        Long documents are truncated at ``_MAX_CHARS`` characters to avoid
        hitting spaCy's internal length limits.

        Parameters
        ----------
        text : str
            Preprocessed, clean text.

        Returns
        -------
        spacy.tokens.Doc
            Annotated document with sentences, tokens, POS tags, and deps.
        """
        if len(text) > _MAX_CHARS:
            text = text[:_MAX_CHARS]
        return self.nlp(text)

    # ------------------------------------------------------------------
    def sentences(self, text: str) -> List[str]:
        """
        Convenience method: process *text* and return sentence strings.

        Returns
        -------
        List[str]
            One entry per detected sentence.
        """
        doc = self.process(text)
        return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
