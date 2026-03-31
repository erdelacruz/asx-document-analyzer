"""
extractor.py
------------
Event Classification Layer in the document analysis pipeline.

Mode: Inference
---------------
EventClassifier operates in one of two modes depending on whether a
trained classifier head checkpoint is available:

  Trained mode  (checkpoint loaded)
      Sentence embedding  →  EventClassifierHead (linear)  →  softmax
      Labels and confidence scores come directly from the fine-tuned head.

  Zero-shot mode  (no checkpoint)
      Sentence embedding  →  cosine similarity to anchor phrases + regex
      →  softmax over combined scores
      This is the out-of-the-box baseline before any training.

In both modes the section-heading pass runs first (high-confidence rule-based
extraction under recognised headings), and sentence-level noise filtering is
applied via TextPreprocessor.is_noise_sentence().

Training
--------
Use analyzer/trainer.py + train.py to produce a checkpoint, then pass
it via --checkpoint to main.py to activate trained mode.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    import torch
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

from .classifier import EventClassifierHead, LABEL_NAMES, NUM_CLASSES
from .preprocessor import TextPreprocessor


# ---------------------------------------------------------------------------
# Zero-shot hyper-parameters (used when no checkpoint is loaded)
# ---------------------------------------------------------------------------

_EMB_WEIGHT   = 0.7
_REGEX_WEIGHT = 0.3
MIN_SIMILARITY        = 0.42   # neutrality gate on raw cosine similarity
CONFIDENCE_THRESHOLD  = 0.52   # minimum softmax probability to assign a label


# ---------------------------------------------------------------------------
# Anchor phrases for zero-shot mode
# ---------------------------------------------------------------------------

_MILESTONE_ANCHORS: List[str] = [
    "The company successfully completed the project and delivered the milestone.",
    "We achieved our revenue targets and closed the acquisition.",
    "The platform was launched and the product was shipped to customers.",
    "Management announced the completion of the integration and deployment.",
    "The agreement was signed and the new facility was established.",
    "Revenue grew significantly and the company reached its financial goals.",
    "The merger was finalized and the deal was closed ahead of schedule.",
    "Initial laboratory testing has been completed and results achieved.",
    "Bench-scale screening achieved greater than 85 percent recovery.",
]

_CATALYST_ANCHORS: List[str] = [
    "The company expects to launch the new product in the next quarter.",
    "Management provided guidance for revenue growth in fiscal year 2025.",
    "We anticipate strong demand and plan to expand into new markets next year.",
    "An upcoming catalyst will be the Q2 2025 product release.",
    "The solar program will advance work on recovery pathways for silver and polysilicon.",
    "We forecast earnings growth and will provide updated guidance shortly.",
    "Next stage focus: the program will commence the next phase of development.",
    "Testing on end-of-life solar panel materials has commenced as the next phase.",
    "Materials processing will advance as part of the company's critical minerals strategy.",
]


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

_MILESTONE_PATTERNS: List[str] = [
    r"\b(?:has\s+been\s+|was\s+|were\s+|have\s+been\s+|successfully\s+)?"
    r"(?:completed?|achieved?|delivered?|finished?|launched?|released?|"
    r"accomplished?|deployed?|shipped?|merged?|closed?|resolved?|rolled?\s+out)\b",
    r"\bwent\s+live\b",
    r"\bmilestone\s+(?:reached?|achieved?|met|hit|completed?)\b",
    r"\bdemonstrated?\b",
    r"\bscreening\s+has\s+achieved\b",
    r"(?:✓|✅|☑|✔|☒)",
    r"\[x\]",
]

_CATALYST_PATTERNS: List[str] = [
    r"\b(?:upcoming|forthcoming|imminent)\b",
    r"\b(?:expected?|anticipated?|scheduled)\s+(?:for|to|in|by)\b",
    r"\b(?:next|upcoming)\s+(?:stage|phase|quarter|Q[1-4]|month|week|release|version|year)\b",
    r"\bQ[1-4]\s*20[2-9]\d\b",
    r"\bH[12]\s*20[2-9]\d\b",
    r"\b(?:fiscal|calendar)\s+(?:year\s+)?20[2-9]\d\b",
    r"\bcatalyst\b",
    r"\bwill\s+(?:advance|launch|release|deploy|commence|begin|start|expand|provide|enable|drive)\b",
    r"\b(?:planned?\s+for|slated\s+for|targeted\s+for|on\s+track\s+for)\b",
    r"\bguidance\b",
    r"\boutlook\b",
    r"\bforecast\b",
    r"\banticipat\w+\b",
    r"\bexpect\w*\b",
    r"\bhas\s+commenced\b",
    r"\badvancing\b",
]

_MILESTONE_HEADING_PATTERNS: List[str] = [
    r"milestones?\s+(?:done|completed?|achieved?|accomplished?|delivered?)",
    r"(?:completed?|achieved?|accomplished?|delivered?)\s+milestones?",
    r"key\s+(?:achievements?|accomplishments?|deliverables?)",
    r"(?:what(?:'s|s)?\s+)?(?:been\s+)?done",
    r"completed?\s+(?:items?|tasks?|work)",
    r"achievements?",
    r"progress\s+(?:made|update|summary)",
    r"results?\s+(?:so\s+far|to\s+date)",
    r"past\s+milestones?",
]

_CATALYST_HEADING_PATTERNS: List[str] = [
    r"upcoming\s+catalysts?",
    r"key\s+catalysts?",
    r"catalysts?\s+(?:ahead|to\s+watch|for\s+growth)",
    r"(?:next|upcoming|future)\s+(?:quarter|month|week|sprint|release|milestones?|events?|stage|phase)",
    r"upcoming\s+(?:events?|releases?|drivers?)",
    r"pipeline",
    r"roadmap",
    r"what(?:'s|s)?\s+(?:next|coming)",
    r"future\s+(?:plans?|outlook|highlights?)",
    r"guidance",
    r"outlook",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compile(patterns: List[str]) -> List[re.Pattern]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def _matches_any(text: str, compiled: List[re.Pattern]) -> bool:
    return any(p.search(text) for p in compiled)


def _clean_line(text: str) -> str:
    text = re.sub(r"^[\s\-*•►▸→·]+", "", text)
    text = re.sub(r"^\[[ xX]\]\s*", "", text)
    text = re.sub(r"^\d+[.)]\s+", "", text)
    text = re.sub(r"^[a-zA-Z][.)]\s+", "", text)
    text = re.sub(r"^#{1,6}\s+", "", text)
    text = re.sub(r"^(?:✓|✅|☑|✔|☒|☐|□)\s*", "", text)
    return text.strip()


def _deduplicate(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out:  List[str] = []
    for item in items:
        key = re.sub(r"\s+", " ", item).lower().strip()
        if key not in seen and len(item) > 4:
            seen.add(key)
            out.append(item)
    return out


def _is_generic_header(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if re.match(r"^#{1,6}\s+\S", stripped):
        return True
    if re.match(r"^[A-Z][A-Z\s\d:/-]{3,50}$", stripped):
        return True
    return False


# ---------------------------------------------------------------------------
# Public data class
# ---------------------------------------------------------------------------

@dataclass
class ExtractionResult:
    """
    Output of EventClassifier.classify().

    Attributes
    ----------
    milestones        : sentences identified as completed past milestones
    catalysts         : sentences identified as upcoming events / catalysts
    milestone_scores  : softmax confidence per milestone (0–1)
    catalyst_scores   : softmax confidence per catalyst  (0–1)
    mode              : "trained" or "zero-shot"
    """

    milestones:       List[str]   = field(default_factory=list)
    catalysts:        List[str]   = field(default_factory=list)
    milestone_scores: List[float] = field(default_factory=list)
    catalyst_scores:  List[float] = field(default_factory=list)
    mode:             str         = "zero-shot"

    def total(self) -> int:
        return len(self.milestones) + len(self.catalysts)

    def as_dict(self) -> dict:
        return {
            "mode":             self.mode,
            "milestones":       self.milestones,
            "milestone_scores": self.milestone_scores,
            "catalysts":        self.catalysts,
            "catalyst_scores":  self.catalyst_scores,
        }


# ---------------------------------------------------------------------------
# Classifier heads (zero-shot mode helpers)
# ---------------------------------------------------------------------------

class _MilestoneHead:
    def __init__(self) -> None:
        self._patterns         = _compile(_MILESTONE_PATTERNS)
        self._heading_patterns = _compile(_MILESTONE_HEADING_PATTERNS)

    def score(self, emb, anchors, text: str) -> Tuple[float, float]:
        sims      = F.cosine_similarity(emb.unsqueeze(0), anchors)
        emb_score = sims.mean().item()
        reg_score = 1.0 if _matches_any(text, self._patterns) else 0.0
        return _EMB_WEIGHT * emb_score + _REGEX_WEIGHT * reg_score, emb_score


class _CatalystHead:
    def __init__(self) -> None:
        self._patterns         = _compile(_CATALYST_PATTERNS)
        self._heading_patterns = _compile(_CATALYST_HEADING_PATTERNS)

    def score(self, emb, anchors, text: str) -> Tuple[float, float]:
        sims      = F.cosine_similarity(emb.unsqueeze(0), anchors)
        emb_score = sims.mean().item()
        reg_score = 1.0 if _matches_any(text, self._patterns) else 0.0
        return _EMB_WEIGHT * emb_score + _REGEX_WEIGHT * reg_score, emb_score


# ---------------------------------------------------------------------------
# Main classifier
# ---------------------------------------------------------------------------

class EventClassifier:
    """
    Classifies sentences as past milestones, upcoming catalysts, or neutral.

    Operates in two modes depending on whether a trained checkpoint exists:

      Trained mode  — uses the fine-tuned EventClassifierHead (linear layer
                      + softmax).  Load via the ``checkpoint`` parameter.

      Zero-shot mode — uses cosine similarity to anchor phrases combined with
                       regex pattern signals.  Works out of the box.

    Parameters
    ----------
    tokenizer  : DocumentTokenizer
    encoder    : TransformerEncoder
    threshold  : float   minimum softmax confidence to classify a sentence
    checkpoint : str | None  path to a saved classifier_head.pt file
    """

    def __init__(
        self,
        tokenizer,
        encoder,
        threshold: float = CONFIDENCE_THRESHOLD,
        checkpoint: Optional[str] = None,
    ) -> None:
        self.threshold  = threshold
        self._milestone = _MilestoneHead()
        self._catalyst  = _CatalystHead()
        self._noise_chk = TextPreprocessor.is_noise_sentence

        # ── Try to load a trained head ────────────────────────────────
        self._trained_head: Optional[EventClassifierHead] = None
        if checkpoint and Path(checkpoint).exists():
            hidden = encoder.model.config.hidden_size
            self._trained_head = EventClassifierHead.load(checkpoint, hidden)
            print(f"Loaded classifier checkpoint: {checkpoint}", flush=True)

        if self._trained_head is None:
            # Pre-compute anchor embeddings for zero-shot mode
            self._m_anchors = self._encode(tokenizer, encoder, _MILESTONE_ANCHORS)
            self._c_anchors = self._encode(tokenizer, encoder, _CATALYST_ANCHORS)

    # ------------------------------------------------------------------
    @staticmethod
    def _encode(tok, enc, texts: List[str]) -> "torch.Tensor":
        return enc.encode_batch(tok.encode(texts))

    # ------------------------------------------------------------------
    def classify(
        self,
        sentences: List[str],
        embeddings: "torch.Tensor",
        raw_text: str = "",
    ) -> ExtractionResult:
        """
        Classify each sentence and return an ExtractionResult.

        Parameters
        ----------
        sentences  : list of sentence strings
        embeddings : tensor [n_sentences, hidden_size]
        raw_text   : clean text used for the section-heading pass
        """
        result = ExtractionResult(
            mode="trained" if self._trained_head else "zero-shot"
        )

        # ── Stage 1: section-heading pass (rule-based, high confidence) ─
        if raw_text:
            sec, covered = self._section_pass(raw_text)
            result.milestones.extend(sec.milestones)
            result.catalysts.extend(sec.catalysts)
            result.milestone_scores.extend([1.0] * len(sec.milestones))
            result.catalyst_scores.extend([1.0]  * len(sec.catalysts))
        else:
            covered: Set[str] = set()

        # ── Stage 2: sentence-level classification ───────────────────
        for i, sent in enumerate(sentences):
            if not sent or len(sent) < 15:
                continue
            if sent.lower().strip() in covered:
                continue
            if self._noise_chk(sent):
                continue

            emb     = embeddings[i]
            cleaned = _clean_line(sent)
            if not cleaned or len(cleaned) <= 4:
                continue

            if self._trained_head is not None:
                self._classify_trained(emb, cleaned, result)
            else:
                self._classify_zero_shot(emb, sent, cleaned, result)

        result.milestones = _deduplicate(result.milestones)
        result.catalysts  = _deduplicate(result.catalysts)
        return result

    # ------------------------------------------------------------------
    def _classify_trained(self, emb, cleaned: str, result: ExtractionResult) -> None:
        """Use the fine-tuned linear head + softmax."""
        labels, probs = self._trained_head.predict(emb.unsqueeze(0))
        label_idx = labels[0].item()
        prob_vec  = probs[0]

        if label_idx == 1 and prob_vec[1].item() >= self.threshold:
            result.milestones.append(cleaned)
            result.milestone_scores.append(round(prob_vec[1].item(), 3))
        elif label_idx == 2 and prob_vec[2].item() >= self.threshold:
            result.catalysts.append(cleaned)
            result.catalyst_scores.append(round(prob_vec[2].item(), 3))

    def _classify_zero_shot(self, emb, raw: str, cleaned: str, result: ExtractionResult) -> None:
        """Use cosine similarity to anchors + regex + softmax."""
        m_score, m_raw = self._milestone.score(emb, self._m_anchors, raw)
        c_score, c_raw = self._catalyst.score(emb, self._c_anchors, raw)

        # Neutrality gate
        if max(m_raw, c_raw) < MIN_SIMILARITY:
            return

        probs  = F.softmax(torch.tensor([m_score, c_score]), dim=0)
        m_prob = probs[0].item()
        c_prob = probs[1].item()

        if m_prob >= c_prob and m_prob >= self.threshold:
            result.milestones.append(cleaned)
            result.milestone_scores.append(round(m_prob, 3))
        elif c_prob > m_prob and c_prob >= self.threshold:
            result.catalysts.append(cleaned)
            result.catalyst_scores.append(round(c_prob, 3))

    # ------------------------------------------------------------------
    # Section heading pass
    # ------------------------------------------------------------------

    def _section_pass(self, text: str) -> Tuple[ExtractionResult, Set[str]]:
        lines   = text.splitlines()
        result  = ExtractionResult()
        covered: Set[str] = set()
        i = 0
        while i < len(lines):
            stripped = lines[i].strip()
            category = self._detect_heading(stripped)
            if category:
                i += 1
                blank_streak = 0
                while i < len(lines):
                    item = lines[i].strip()
                    if not item:
                        blank_streak += 1
                        if blank_streak > 2:
                            break
                        i += 1
                        continue
                    blank_streak = 0
                    if self._detect_heading(item) or _is_generic_header(item):
                        break
                    if not self._noise_chk(item):
                        cleaned = _clean_line(item)
                        if cleaned and len(cleaned) > 4:
                            bucket: List[str] = getattr(result, category)
                            if cleaned not in bucket:
                                bucket.append(cleaned)
                            covered.add(item.lower().strip())
                    i += 1
            else:
                i += 1
        return result, covered

    def _detect_heading(self, line: str) -> Optional[str]:
        clean = re.sub(r"^[#*\-=_>\s]+", "", line).rstrip(":").strip()
        if not clean:
            return None
        if _matches_any(clean, self._milestone._heading_patterns):
            return "milestones"
        if _matches_any(clean, self._catalyst._heading_patterns):
            return "catalysts"
        return None
