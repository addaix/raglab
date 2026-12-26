"""Citer / Verifier as pure code: confirm that each result supports its use.

A :class:`~raglab.agent.Citer` receives the final ranked results and returns them.
Verification needs a *claim* (what the result is being used for); the agent has no
generated text, so the claim comes from an injected ``claim_of`` (by default the
``evidence_quote`` a graded evaluator recorded, see :mod:`raglab.judging`). That quote
comes from the content the judge read, of which the result's text may be a snippet: the
evaluator records the span it copies too (``evidence_text``), and both are read here. The
judgement itself is an injected :data:`Verifier` ``(claim, result) -> Verdict``.

Two deterministic verifiers ship, needing no model and no dependency:

- :func:`quote_verifier`: the claim is a quote; supported iff it occurs verbatim
  (whitespace and case insensitive) in the result's text, or in its ``evidence_text``;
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

A *generated* answer is verified claim by claim (:func:`verify_answer`): a claim is
supported iff at least one of the results the generator was given supports it.

>>> report = verify_answer("Cats purr. Fish swim.", [hit], verifier=make_overlap_verifier(min_words=1))
>>> [c.supported for c in report.checks], report.unsupported_rate
([True, False], 0.5)
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from .agent import Result

#: The metadata a graded evaluator records on a result: the quote its judge gave, and the
#: span of the judged content that the quote copies (empty when it is not in there).
EVIDENCE_QUOTE = "evidence_quote"
EVIDENCE_TEXT = "evidence_text"

__all__ = [
    "Verdict",
    "Verifier",
    "Citation",
    "quote_verifier",
    "make_overlap_verifier",
    "evidence_claim_of",
    "cite_claims",
    "make_citer",
    "ClaimCheck",
    "AnswerReport",
    "split_sentences",
    "verify_answer",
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


def _texts(result: Result) -> tuple[str, ...]:
    """What a result can support a claim with: its text, and the evidence recorded on it."""
    recorded = (result.metadata or {}).get(EVIDENCE_TEXT)
    return (result.text or "", recorded if isinstance(recorded, str) else "")


def quote_verifier(claim: str, result: Result, *, min_chars: int = 3) -> Verdict:
    """Supported iff *claim* occurs verbatim (normalised) in the result's text or evidence."""
    needle = _norm(claim)
    if len(needle) < min_chars:
        return Verdict(False, reason=f"claim shorter than {min_chars} characters")
    if any(needle in _norm(text) for text in _texts(result)):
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
        text, recorded = _texts(result)
        # for the quote that it copies, the recorded span is one unit, wrapped or not
        whole = _norm(claim) == _norm(recorded)
        spans = [recorded] if whole else _SENTENCE.split(recorded)
        for sentence in [*_SENTENCE.split(text), *spans]:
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
    quote = (result.metadata or {}).get(EVIDENCE_QUOTE)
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
    unsupported: Unsupported | None = None,
    require_claim: bool = False,
) -> Callable[[Sequence[Result]], Sequence[Result]]:
    """Build a :class:`~raglab.agent.Citer` that verifies each result's claim.

    Each result carries the verdict in ``metadata['citation']``
    (``{'supported', 'claim', 'evidence_quote', 'reason'}``). ``unsupported``:
    ``'drop'`` removes failing results, ``'flag'`` and ``'keep'`` leave them in
    order (``'keep'`` without annotating them). By default failing results are dropped,
    except where the claim is a quote that a graded evaluator recorded: that evaluator
    kept the result knowing whether it found the quote, so the result is flagged (a
    quote put in the place of one that was not found is flagged too).
    A result carries one claim, also when several sub-tasks found it. A
    result with no claim has nothing to verify: kept as is, or dropped when
    ``require_claim``. Order is preserved.

    >>> from ir import SearchHit
    >>> recorded = {"evidence_quote": "cats bark", "evidence_text": ""}
    >>> hit = SearchHit("a", "k", 1.0, "Cats purr.", recorded)
    >>> [r.metadata["citation"]["supported"] for r in make_citer()([hit])]
    [False]
    >>> make_citer(unsupported="drop")([hit])
    []
    """
    if unsupported not in (None, "drop", "flag", "keep"):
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
            metadata = result.metadata or {}
            recorded = EVIDENCE_TEXT in metadata and claim == evidence_claim_of(result)
            if recorded and (span := _texts(result)[1]):
                recorded = _norm(span) == _norm(claim)  # else the quote was replaced
            policy = unsupported or ("flag" if recorded else "drop")
            if not verdict.supported and policy == "drop":
                continue
            if not verdict.supported and policy == "keep":
                out.append(result)
                continue
            citation: dict[str, Any] = {
                "supported": verdict.supported,
                "claim": claim,
                "evidence_quote": verdict.evidence_quote,
                "reason": verdict.reason,
            }
            out.append(replace(result, metadata={**metadata, "citation": citation}))
        return out

    return citer


@dataclass(frozen=True)
class ClaimCheck:
    """One generated claim, with the verdict of every result it was checked against.

    ``supporting`` lists the supporting artifacts only when there are enough of them
    (``min_supporting``); ``reasons`` says why it is unsupported otherwise.
    """

    claim: str
    citations: tuple[Citation, ...] = ()
    min_supporting: int = 1

    @property
    def supporting(self) -> tuple[str, ...]:
        """Distinct supporting artifact ids, in result order; empty unless enough support."""
        ids = tuple(
            dict.fromkeys(c.artifact_id for c in self.citations if c.verdict.supported)
        )
        return ids if len(ids) >= self.min_supporting else ()

    @property
    def supported(self) -> bool:
        return bool(self.supporting)

    @property
    def evidence_quote(self) -> str:
        """The first supporting result's quote ('' when unsupported)."""
        return next(
            (
                c.verdict.evidence_quote
                for c in self.citations
                if c.verdict.supported and self.supported
            ),
            "",
        )

    @property
    def reasons(self) -> tuple[str, ...]:
        """Why the claim is unsupported (empty when supported)."""
        if self.supported:
            return ()
        found = {c.artifact_id for c in self.citations if c.verdict.supported}
        if found:
            return (
                f"{len(found)} of the {self.min_supporting} required results support it",
            )
        return tuple(c.verdict.reason for c in self.citations)


@dataclass(frozen=True)
class AnswerReport:
    """Every claim of a generated answer, checked against the results it was given."""

    checks: tuple[ClaimCheck, ...]

    @property
    def unsupported(self) -> tuple[ClaimCheck, ...]:
        return tuple(c for c in self.checks if not c.supported)

    @property
    def unsupported_rate(self) -> float | None:
        """Share of claims no result supports; ``None`` for an answer with no claim."""
        return len(self.unsupported) / len(self.checks) if self.checks else None


def split_sentences(text: str) -> list[str]:
    """The default claim splitter: sentences (and lines) of the answer, empties dropped.

    >>> split_sentences("One. Two!  Three")
    ['One.', 'Two!', 'Three']
    """
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def verify_answer(
    answer: str | Sequence[str],
    results: Iterable[Result],
    *,
    verifier: Verifier = quote_verifier,
    splitter: Callable[[str], Sequence[str]] = split_sentences,
    min_supporting: int = 1,
) -> AnswerReport:
    """Verify a generated answer against the results the generator was given.

    ``answer`` is text, cut into claims by ``splitter`` (an injected seam: an LLM claim
    decomposer plugs in here; the default splits after every full stop, so "Dr." ends
    a claim), or the claims already; blank claims are dropped either way. A claim is
    supported iff at least ``min_supporting`` *distinct* results (by artifact id) have a
    supporting verdict; each :class:`ClaimCheck` keeps every verdict. A verifier that
    raises counts against the claim (:func:`cite_claims`); no results means every claim
    is unsupported. Pure code: no model unless the injected verifier or splitter is one.
    The verifier sees one result at a time, so a claim that needs two results together
    is not verifiable here.
    """
    if min_supporting < 1:
        raise ValueError("min_supporting must be at least 1")
    results = list(results)  # a generator must survive every claim
    claims = splitter(answer) if isinstance(answer, str) else answer
    return AnswerReport(
        tuple(
            ClaimCheck(
                claim,
                tuple(cite_claims([claim], results, verifier=verifier)),
                min_supporting,
            )
            for claim in claims
            if claim and claim.strip()
        )
    )
