"""Citer / Verifier as pure code: confirm that each result supports its use.

A :class:`~raglab.agent.Citer` receives the final ranked results and returns them.
Verification needs a *claim* (what the result is being used for); the agent has no
generated text, so the claim comes from an injected ``claim_of`` (by default the
``evidence_quote`` a graded evaluator recorded, see :mod:`raglab.judging`). The
judgement itself is an injected :data:`Verifier` ``(claim, result) -> Verdict``.

Two deterministic verifiers ship, needing no model and no dependency:

- :func:`quote_verifier`: the claim is a quote; supported iff it occurs verbatim
  (whitespace and case insensitive) in the result's text;
- :func:`make_overlap_verifier`: supported iff enough of the claim's words occur in
  one sentence of the text (a lexical check, strictly weaker than an NLI model,
  which can be injected at the same seam).

>>> from ir import SearchHit
>>> hit = SearchHit("a", "k", 1.0, "Cats purr. Dogs bark loudly.", {})
>>> quote_verifier("dogs  BARK", hit).supported
True
>>> quote_verifier("fish swim", hit).supported
False
>>> citer = make_citer(claim_of=lambda r: "fish swim")
>>> citer([hit])
[]
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from .agent import Result

__all__ = [
    "Verdict",
    "Verifier",
    "Citation",
    "quote_verifier",
    "make_overlap_verifier",
    "evidence_claim_of",
    "cite_claims",
    "make_citer",
]

#: What to do with a result whose claim is not supported.
Unsupported = Literal["drop", "flag", "keep"]


@dataclass(frozen=True)
class Verdict:
    """A verifier's answer: supported or not, the span that shows it, and why not."""

    supported: bool
    evidence_quote: str = ""
    reason: str = ""


#: ``(claim, result) -> Verdict``: the open-closed seam (a model-backed NLI check
#: plugs in here).
Verifier = Callable[[str, Result], Verdict]


@dataclass(frozen=True)
class Citation:
    """One claim checked against one result."""

    claim: str
    artifact_id: str
    verdict: Verdict


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


_WORD = re.compile(r"\w+", re.UNICODE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def quote_verifier(claim: str, result: Result, *, min_chars: int = 3) -> Verdict:
    """Supported iff *claim* occurs verbatim in the result's text (normalised)."""
    needle = _norm(claim)
    if len(needle) < min_chars:
        return Verdict(False, reason=f"claim shorter than {min_chars} characters")
    if needle in _norm(result.text or ""):
        return Verdict(True, evidence_quote=claim.strip())
    return Verdict(False, reason="quote not found in the result's text")


def make_overlap_verifier(*, min_overlap: float = 0.6, min_words: int = 2) -> Verifier:
    """A verifier: supported iff a sentence holds ``min_overlap`` of the claim's words.

    The best-matching sentence is the ``evidence_quote``. Word sets are compared
    case-insensitively; a claim with fewer than ``min_words`` words is refused.
    """

    def verifier(claim: str, result: Result) -> Verdict:
        words = {w.casefold() for w in _WORD.findall(claim)}
        if len(words) < min_words:
            return Verdict(False, reason=f"claim has fewer than {min_words} words")
        best, best_share = "", 0.0
        for sentence in _SENTENCE.split(result.text or ""):
            share = len(words & {w.casefold() for w in _WORD.findall(sentence)}) / len(
                words
            )
            if share > best_share:
                best, best_share = sentence.strip(), share
        if best_share >= min_overlap:
            return Verdict(True, evidence_quote=best)
        return Verdict(
            False, reason=f"best sentence covers {best_share:.0%} of the claim's words"
        )

    return verifier


def evidence_claim_of(result: Result) -> str | None:
    """Default claim: the result's ``metadata['evidence_quote']``, if it has one."""
    quote = (result.metadata or {}).get("evidence_quote")
    return quote if isinstance(quote, str) and quote.strip() else None


def cite_claims(
    claims: Sequence[str],
    results: Sequence[Result],
    *,
    verifier: Verifier = quote_verifier,
) -> list[Citation]:
    """Check every claim against every result (for the generation layer's use).

    A verifier that raises is recorded as unsupported with the error as reason,
    never guessed.
    """
    out: list[Citation] = []
    for claim in claims:
        for result in results:
            try:
                verdict = verifier(claim, result)
            except Exception as exc:  # a verifier fails closed
                verdict = Verdict(False, reason=f"verifier error: {exc!r}")
            out.append(Citation(claim, result.artifact_id, verdict))
    return out


def make_citer(
    verifier: Verifier = quote_verifier,
    *,
    claim_of: Callable[[Result], str | None] = evidence_claim_of,
    unsupported: Unsupported = "drop",
    require_claim: bool = False,
) -> Callable[[Sequence[Result]], Sequence[Result]]:
    """Build a :class:`~raglab.agent.Citer` that verifies each result's claim.

    Each result carries the verdict in ``metadata['citation']``
    (``{'supported', 'claim', 'evidence_quote', 'reason'}``). ``unsupported``:
    ``'drop'`` removes failing results, ``'flag'`` and ``'keep'`` leave them in
    order (``'keep'`` without annotating them). A result with no claim has nothing
    to verify: kept as is, or dropped when ``require_claim``. Order is preserved.
    """
    if unsupported not in ("drop", "flag", "keep"):
        raise ValueError(f"unsupported must be drop, flag or keep, not {unsupported!r}")

    def citer(results: Sequence[Result]) -> Sequence[Result]:
        out: list[Result] = []
        for result in results:
            claim = claim_of(result)
            if not claim:
                if not require_claim:
                    out.append(result)
                continue
            try:
                verdict = verifier(claim, result)
            except Exception as exc:  # a verifier fails closed
                verdict = Verdict(False, reason=f"verifier error: {exc!r}")
            if not verdict.supported and unsupported == "drop":
                continue
            if not verdict.supported and unsupported == "keep":
                out.append(result)
                continue
            citation: dict[str, Any] = {
                "supported": verdict.supported,
                "claim": claim,
                "evidence_quote": verdict.evidence_quote,
                "reason": verdict.reason,
            }
            out.append(
                replace(result, metadata={**result.metadata, "citation": citation})
            )
        return out

    return citer
