"""
preprocessor.py
---------------
Text Preprocessor stage in the document analysis pipeline.

Responsibilities
----------------
  1. Normalize line endings, unicode whitespace, smart quotes
  2. Remove structural noise: page numbers, repeated separators
  3. Remove boilerplate lines: emails, URLs, phone numbers, addresses,
     contact-info blocks, disclaimer footers, ASX header fragments
  4. Collapse excessive blank lines

The output is clean, normalised text ready for the tokenizer.
"""

import re
import unicodedata


# ---------------------------------------------------------------------------
# Structural noise patterns
# ---------------------------------------------------------------------------

_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s+)?\d+(?:\s+of\s+\d+)?\s*$"
    r"|^\s*[-–—]\s*\d+\s*[-–—]\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_SEPARATOR_RE   = re.compile(r"[-=_~]{4,}")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_UNICODE_SPC_RE = re.compile(r"[\u00a0\u2000-\u200b\u202f\u3000]")

_QUOTE_MAP = str.maketrans(
    "\u2018\u2019\u201c\u201d\u2013\u2014\u2026",
    "''\"\"--.",
)


# ---------------------------------------------------------------------------
# Boilerplate / noise line patterns
# Each pattern is tested against a single stripped line.
# Lines matching ANY pattern are removed before sentence splitting.
# ---------------------------------------------------------------------------

_NOISE_LINE_PATTERNS = [
    # Email addresses
    re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),

    # Contact-field labels  "E: ...", "W: ...", "P: ...", "F: ...", "Ph: ..."
    re.compile(
        r"^\s*(?:E|W|P|F|Ph|Tel|Fax|Email|Web|Website|Phone|Mobile|M)\s*[:\-]\s*\S",
        re.IGNORECASE,
    ),

    # Bare URLs / web addresses
    re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE),
    re.compile(r"^\s*\S+\.(?:com|com\.au|org|net|io|co)\s*$", re.IGNORECASE),

    # Phone / fax number lines  (08 1234 5678, +61 8 …, (08) …)
    re.compile(r"^\s*(?:\+?61[\s\-]?)?(?:\(0\d\)|\d{2})[\s\-]?\d{4}[\s\-]?\d{4}\s*$"),
    re.compile(r"^\s*\d[\d\s\-()]{7,}\d\s*$"),

    # Australian postcodes / state abbreviations alone or with suburb
    re.compile(r"\b(?:NSW|VIC|QLD|SA|WA|TAS|NT|ACT)\s+\d{4}\b"),
    re.compile(r"^\s*[A-Za-z\s]+\s+(?:NSW|VIC|QLD|SA|WA|TAS|NT|ACT)\s+\d{4}\s*$"),

    # PO/Street address prefixes
    re.compile(
        r"^\s*(?:PO\s+Box|GPO\s+Box|Locked\s+Bag|Level\s+\d|Suite\s+\d|Unit\s+\d|"
        r"\d+\s+[A-Z][a-z]+\s+(?:St|Rd|Ave|Dr|Blvd|Ln|Ct|Pl))\b",
        re.IGNORECASE,
    ),

    # ASX / regulatory boilerplate fragments
    re.compile(
        r"^\s*(?:asx\s+announcement|asx\s+release|asx\s+:?\s*[A-Z]{2,6}|"
        r"not\s+for\s+(?:release|distribution|publication)|"
        r"this\s+announcement\s+has\s+been\s+approved\s+for\s+release\s+by\s+the\s+board|"
        r"authorised\s+for\s+release\s+by|"
        r"for\s+further\s+information\s+(?:please\s+)?contact|"
        r"about\s+[A-Z][A-Za-z0-9]+\s*$)\b",
        re.IGNORECASE,
    ),

    # Pure date lines used as document headers  "4th February 2026"
    re.compile(
        r"^\s*\d{1,2}(?:st|nd|rd|th)?\s+"
        r"(?:January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\s+\d{4}\s*$",
        re.IGNORECASE,
    ),

    # Lines that are mostly punctuation / symbols (< 4 alphabetic chars)
    re.compile(r"^[^A-Za-z]{0,3}$"),
]


class TextPreprocessor:
    """
    Cleans and normalises raw PDF text before sentence splitting.

    Usage
    -----
        preprocessor = TextPreprocessor()
        clean_text   = preprocessor.clean(raw_text)
    """

    def clean(self, text: str) -> str:
        """
        Apply all preprocessing steps and return clean text.
        """
        # 1. Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 2. Replace unicode whitespace
        text = _UNICODE_SPC_RE.sub(" ", text)

        # 3. Smart quotes / dashes → ASCII
        text = text.translate(_QUOTE_MAP)

        # 4. Remove page numbers
        text = _PAGE_NUM_RE.sub("", text)

        # 5. Remove repeated separators
        text = _SEPARATOR_RE.sub("", text)

        # 6. Normalize whitespace per line
        lines = [" ".join(line.split()) for line in text.split("\n")]
        text  = "\n".join(lines)

        # 7. Remove noise / boilerplate lines
        text = self._remove_noise_lines(text)

        # 8. Collapse excessive blank lines
        text = _MULTI_BLANK_RE.sub("\n\n", text)

        return text.strip()

    # ------------------------------------------------------------------
    @staticmethod
    def _remove_noise_lines(text: str) -> str:
        """
        Drop lines that match any boilerplate / contact-info pattern.
        """
        kept = []
        for line in text.split("\n"):
            stripped = line.strip()
            if any(p.search(stripped) for p in _NOISE_LINE_PATTERNS):
                continue
            kept.append(line)
        return "\n".join(kept)

    # ------------------------------------------------------------------
    def normalize_unicode(self, text: str) -> str:
        return unicodedata.normalize("NFC", text)

    # ------------------------------------------------------------------
    @staticmethod
    def is_noise_sentence(text: str) -> bool:
        """
        Returns True if a sentence should be skipped during classification.

        Called by the EventClassifier to guard against sentences that passed
        through line-level filtering but still represent noise.
        """
        stripped = text.strip()

        # Too short to carry meaning
        if len(stripped) < 20:
            return True

        # Matches any boilerplate pattern
        if any(p.search(stripped) for p in _NOISE_LINE_PATTERNS):
            return True

        # Ratio of alphabetic chars is too low (mostly numbers/symbols)
        alpha_ratio = sum(c.isalpha() for c in stripped) / max(len(stripped), 1)
        if alpha_ratio < 0.40:
            return True

        return False
