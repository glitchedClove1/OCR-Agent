"""Error-rate metrics (docs/eval_harness.md §4.2–4.3).

CER/WER = (substitutions + deletions + insertions) / reference length, computed by jiwer.
We keep the raw counts, not just the rate, so a whole split can be summarised two ways:
  - pooled:   sum of all edits / sum of all reference lengths (the usual "corpus CER")
  - mean:     average of the per-receipt rates (every receipt weighs the same)
Field scores (exact match, line-item F1) come later, once something outputs JSON (§5).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import jiwer

from .text import normalize_whitespace


@dataclass(frozen=True)
class ErrorCounts:
    substitutions: int
    deletions: int
    insertions: int
    ref_len: int  # characters (CER) or words (WER) in the reference

    @property
    def edits(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        """Error rate. With an empty reference: 0 if nothing was predicted, else infinity."""
        if self.ref_len == 0:
            return 0.0 if self.edits == 0 else float("inf")
        return self.edits / self.ref_len


def char_errors(reference: str, hypothesis: str) -> ErrorCounts:
    ref, hyp = normalize_whitespace(reference), normalize_whitespace(hypothesis)
    if not ref or not hyp:  # jiwer is not meant for empty strings; the answer is trivial anyway
        return ErrorCounts(0, len(ref), len(hyp), len(ref))
    o = jiwer.process_characters(ref, hyp)
    return ErrorCounts(o.substitutions, o.deletions, o.insertions, len(ref))


def word_errors(reference: str, hypothesis: str) -> ErrorCounts:
    ref, hyp = normalize_whitespace(reference), normalize_whitespace(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()
    if not ref_words or not hyp_words:
        return ErrorCounts(0, len(ref_words), len(hyp_words), len(ref_words))
    o = jiwer.process_words(ref, hyp)
    return ErrorCounts(o.substitutions, o.deletions, o.insertions, len(ref_words))


def cer(reference: str, hypothesis: str) -> float:
    return char_errors(reference, hypothesis).rate


def wer(reference: str, hypothesis: str) -> float:
    return word_errors(reference, hypothesis).rate


def pooled_rate(counts: Iterable[ErrorCounts]) -> float:
    counts = list(counts)
    total_ref = sum(c.ref_len for c in counts)
    total_edits = sum(c.edits for c in counts)
    if total_ref == 0:
        return 0.0 if total_edits == 0 else float("inf")
    return total_edits / total_ref


def mean_rate(counts: Iterable[ErrorCounts]) -> float:
    rates = [c.rate for c in counts if c.ref_len > 0]
    return sum(rates) / len(rates) if rates else 0.0
