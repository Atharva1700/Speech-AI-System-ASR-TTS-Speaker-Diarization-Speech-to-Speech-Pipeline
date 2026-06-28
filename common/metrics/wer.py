"""
common/metrics/wer.py

Word Error Rate / Character Error Rate computation for ASR evaluation.
Wraps jiwer with text normalization matching common ASR-eval conventions
(lowercase, punctuation stripping, whitespace collapsing) so WER numbers
are comparable across runs and against published Whisper benchmarks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

import jiwer

_PUNCT_RE = re.compile(r"[^\w\s']")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = _PUNCT_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


@dataclass
class WERResult:
    wer: float
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    n_references: int


def compute_wer(references: List[str], hypotheses: List[str], normalize: bool = True) -> WERResult:
    """
    Compute corpus-level WER and CER.
    references / hypotheses: parallel lists of ground-truth and predicted transcripts.
    """
    assert len(references) == len(hypotheses), "references and hypotheses must be the same length"

    if normalize:
        references = [normalize_text(r) for r in references]
        hypotheses = [normalize_text(h) for h in hypotheses]

    transform = jiwer.Compose(
        [
            jiwer.RemoveMultipleSpaces(),
            jiwer.Strip(),
            jiwer.ReduceToListOfListOfWords(),
        ]
    )

    wer_out = jiwer.process_words(references, hypotheses, reference_transform=transform, hypothesis_transform=transform)
    cer = jiwer.cer(references, hypotheses)

    return WERResult(
        wer=wer_out.wer,
        cer=cer,
        substitutions=wer_out.substitutions,
        deletions=wer_out.deletions,
        insertions=wer_out.insertions,
        hits=wer_out.hits,
        n_references=sum(len(r.split()) for r in references),
    )


def per_utterance_wer(references: List[str], hypotheses: List[str], normalize: bool = True) -> List[float]:
    """Per-utterance WER — useful for finding worst-case failures and for ablation breakdowns by accent/domain."""
    results = []
    for ref, hyp in zip(references, hypotheses):
        r = normalize_text(ref) if normalize else ref
        h = normalize_text(hyp) if normalize else hyp
        if len(r.strip()) == 0:
            results.append(0.0 if len(h.strip()) == 0 else 1.0)
            continue
        results.append(jiwer.wer(r, h))
    return results
