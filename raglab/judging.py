"""Graded rubric judging — every candidate gets a level, three axes and evidence (raglab#8).

A binary relevant/not cannot say "mentions the word but is not about it". The
evaluator built by :func:`make_graded_rubric_evaluator` asks an injected judge,
for **each** candidate in the round's pool, for the three Self-RAG axes
(``is_about``, ``is_supported``, ``is_useful``), a level on an ordered scale and
a verbatim ``evidence_quote`` from the candidate's disclosed content. The judge
proposes; deterministic gates here dispose:

- a level above ``unsupported_cap`` needs ``is_supported`` — topical vocabulary
  without supporting content is capped (the direct fix for on-word distractors);
- with ``require_evidence_quote``, it also needs a quote found verbatim in the
  content the judge was shown (whitespace-insensitive);
- ``calibration_offset`` (levels, learned from a gold slice) shifts every level
  down (positive: the judge over-grades) or up;
- the level options are shown in a fresh random order on every call, against
  position bias.

The result is a :class:`~raglab.agent.Judgement` whose additive ``graded`` map
carries every label, whose ``relevant`` keeps the candidates at or above
``relevant_level`` (each with the judge's quote, if any, in its metadata, for
:func:`raglab.make_citer`), and whose back-edge comes from an injected ``refine`` policy
(none by default: the loop stops). As in :mod:`raglab.llm`, the default judge is
built lazily on :mod:`oa`, so ``import raglab`` stays offline, and a judge that
fails on a candidate leaves it ungraded rather than guessing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, NamedTuple

import ir
from ir.base import best_per_artifact

from .agent import Evaluator, GradedLabel, Judgement, Result, SubTask
from .citing import EVIDENCE_QUOTE, EVIDENCE_TEXT, evidence_claim_of

__all__ = [
    "DEFAULT_LEVELS",
    "DEFAULT_TOPICAL_RUBRIC",
    "GRADING_PROMPT",
    "make_graded_rubric_evaluator",
    "apply_gates",
]

#: Ordered levels, best first.
DEFAULT_LEVELS: tuple[str, ...] = ("core", "strong", "uses-tools", "tangential", "none")

#: What the default levels mean, for a "is this package about TOPIC" question.
DEFAULT_TOPICAL_RUBRIC = """\
- core: the candidate's main purpose IS the topic.
- strong: a substantial, central part of the candidate is about the topic.
- uses-tools: the candidate builds on tools or libraries of the topic (its dependencies or imports establish it) without being about it.
- tangential: the topic is mentioned, or its vocabulary appears, but the content does not establish it.
- none: unrelated.
"""

#: The judge's prompt; ``{levels}`` is shown in a fresh random order each call.
GRADING_PROMPT = """\
Goal: {goal}

Rubric (levels, in no particular order):
{levels}

Definitions:
{rubric}

Candidate {artifact_id}:
---
{content}
---

Answer with one JSON object and nothing else, with keys:
"is_about" (bool: is the candidate topically about the goal?),
"is_supported" (bool: does its content - code, dependencies, imports, full text - actually establish it, beyond a mention of the words?),
"is_useful" (bool: would it help someone pursuing the goal?),
"evidence_quote" (a short span copied VERBATIM from the candidate's content that supports your level),
"level" (one of the rubric's levels).
"""

#: A graded judge: keyword arguments ``goal, artifact_id, content, levels, rubric``
#: -> a mapping with the label's keys, or the raw JSON text of one.
GradedJudge = Callable[..., "Mapping[str, Any] | str"]

#: A refinement policy: ``(task, graded) -> the next SubTask, or None to stop``.
Refine = Callable[[SubTask, Mapping[str, GradedLabel]], "SubTask | None"]

#: Truncate each candidate's disclosed content to this many chars in the prompt.
DFLT_MAX_CONTENT_CHARS = 4000

#: A shorter evidence quote ("a", "the") would be found in almost any content.
DFLT_MIN_QUOTE_CHARS = 8

_log = logging.getLogger(__name__)


def _find_quote(quote: str, content: str) -> str:
    """The span of ``content`` that ``quote`` copies, or ``""`` when there is none.

    Case and runs of whitespace are ignored: judges re-case and re-wrap what they copy.

    >>> _find_quote('a graph library', 'This is A Graph\\n  library.')
    'A Graph\\n  library'
    >>> _find_quote('a tree', 'This is a graph library.')
    ''
    """
    folded: list[str] = []
    origin: list[int] = []  # where in `content` each folded character comes from
    for i, char in enumerate(content):
        if char.isspace():
            if folded and folded[-1] != " ":
                folded.append(" ")
                origin.append(i)
        else:
            for c in char.casefold():  # one character may fold to several
                folded.append(c)
                origin.append(i)
    needle = " ".join(quote.split()).casefold()
    start = "".join(folded).find(needle) if needle else -1
    if start < 0:
        return ""
    return content[origin[start] : origin[start + len(needle) - 1] + 1]


def apply_gates(
    proposed: GradedLabel,
    content: str,
    *,
    levels: Sequence[str] = DEFAULT_LEVELS,
    unsupported_cap: str = "tangential",
    require_evidence_quote: bool = True,
    calibration_offset: float | None = None,
    min_quote_chars: int = DFLT_MIN_QUOTE_CHARS,
) -> GradedLabel:
    """The level a judge's proposal is allowed, after calibration and the gates.

    The quote must be at least ``min_quote_chars`` long and found in ``content``,
    ignoring case and runs of whitespace (judges re-case and re-wrap what they
    copy). ``calibration_offset`` is in levels, rounded half up, so a shift is
    the same at every level.

    >>> label = GradedLabel('core', True, False, True, 'a DAG of tasks')
    >>> apply_gates(label, 'Runs a DAG of tasks asynchronously.').level
    'tangential'
    >>> ok = GradedLabel('core', True, True, True, 'graph  library')
    >>> apply_gates(ok, 'A graph library.').level, apply_gates(ok, 'Nothing here.').level
    ('core', 'tangential')
    >>> apply_gates(ok, 'A graph library.', calibration_offset=1.4).level
    'strong'
    """
    cap = levels.index(unsupported_cap)
    rank = levels.index(proposed.level)
    if calibration_offset:
        rank = min(max(math.floor(rank + calibration_offset + 0.5), 0), len(levels) - 1)
    quote = " ".join(proposed.evidence_quote.split()).casefold()
    quoted = len(quote) >= min_quote_chars and (
        not quote or bool(_find_quote(quote, content))
    )
    if rank < cap and (
        not proposed.is_supported or (require_evidence_quote and not quoted)
    ):
        rank = cap
    return GradedLabel(
        level=levels[rank],
        is_about=proposed.is_about,
        is_supported=proposed.is_supported,
        is_useful=proposed.is_useful,
        evidence_quote=proposed.evidence_quote if quoted else "",
        facet=proposed.facet,
    )


def _parse_label(out: Mapping[str, Any] | str, levels: Sequence[str]) -> GradedLabel:
    """A judge's reply as a :class:`GradedLabel`; raises ``ValueError`` when unusable."""
    if isinstance(out, str):
        match = re.search(r"\{.*\}", out, flags=re.DOTALL)
        if not match:
            raise ValueError(f"no JSON object in the judge's reply: {out[:200]!r}")
        out = json.loads(match.group(0))
    by_name = {lv.casefold(): lv for lv in levels}
    level = by_name.get(str(out.get("level", "")).strip().casefold())
    if level is None:
        raise ValueError(f"level {out.get('level')!r} is not one of {list(levels)}")

    def flag(key: str) -> bool:
        value = out.get(key)
        if isinstance(value, str):
            return value.strip().lower() in ("true", "yes")
        return bool(value)

    return GradedLabel(
        level=level,
        is_about=flag("is_about"),
        is_supported=flag("is_supported"),
        is_useful=flag("is_useful"),
        evidence_quote=str(out.get("evidence_quote") or ""),
    )


def _bodies(
    hits: Sequence[Result], level: str, disclose_kwargs: Mapping[str, Any]
) -> list[str | None]:
    """Each hit's disclosed content at ``level``, None when nothing loads."""
    selection = ir.Selection(
        selected=list(hits), candidates=list(hits), abstained=False, reason="graded"
    )
    disclosed = ir.disclose(selection, level=level, **dict(disclose_kwargs))
    return [d.body or None for d in disclosed]


def _digest(content: str) -> str:
    return hashlib.sha256(content.encode(errors="surrogatepass")).hexdigest()


class _Judged(NamedTuple):
    """A label, the quote the judge gave for it, and the span of the content it copies."""

    label: GradedLabel
    quote: str
    found: str


def _with_evidence(hit: Result, judged: _Judged) -> Result:
    """``hit`` with the judge's quote in its metadata, as :mod:`raglab.citing` reads it.

    What an earlier evaluation recorded is replaced, or removed when this one has no
    quote. A quote that no evaluator recorded (it has no text beside it) is the caller's
    claim: it stays, and the judge's is not recorded.
    """
    metadata = dict(hit.metadata or {})
    if EVIDENCE_TEXT not in metadata and evidence_claim_of(hit):
        return hit
    if EVIDENCE_TEXT in metadata:
        del metadata[EVIDENCE_TEXT]
        metadata.pop(EVIDENCE_QUOTE, None)
    if judged.quote.strip():
        metadata |= {EVIDENCE_QUOTE: judged.quote, EVIDENCE_TEXT: judged.found}
    return hit if metadata == hit.metadata else replace(hit, metadata=metadata)


def make_graded_rubric_evaluator(
    *,
    levels: Sequence[str] = DEFAULT_LEVELS,
    rubric: str = DEFAULT_TOPICAL_RUBRIC,
    judge: GradedJudge | None = None,
    disclose_level: str = "body",
    disclose_kwargs: Mapping[str, Any] | None = None,
    require_evidence_quote: bool = True,
    unsupported_cap: str = "tangential",
    calibration_offset: float | None = None,
    min_quote_chars: int = DFLT_MIN_QUOTE_CHARS,
    relevant_level: str = "uses-tools",
    refine: Refine | None = None,
    rng: random.Random | None = None,
    prompt: str = GRADING_PROMPT,
    max_content_chars: int = DFLT_MAX_CONTENT_CHARS,
    **prompt_function_kwargs: Any,
) -> Evaluator:
    """An :class:`~raglab.agent.Evaluator` that grades every candidate on a rubric.

    Args:
        levels: the ordered levels, best first.
        rubric: what each level means, shown to the judge.
        judge: an injectable graded judge (a test double, or your own router);
            built lazily on :mod:`oa` when omitted.
        disclose_level, disclose_kwargs: what the judge reads — each candidate's
            content through :func:`ir.disclose` at that level (``store=`` /
            ``loader=`` go in ``disclose_kwargs``); a candidate with nothing to
            load is judged on its snippet.
        require_evidence_quote, unsupported_cap, calibration_offset,
            min_quote_chars: the gates, see :func:`apply_gates`.
        relevant_level: the lowest level kept in ``Judgement.relevant``.
        refine: the back-edge policy ``(task, graded) -> SubTask | None``; by
            default none, so the loop stops after one round. The verdict is
            sufficient when it is ``None``, something was kept and no judge call raised.
        rng: the source of the per-call level order (seed it for reproducible
            prompts).

    A label is remembered for the content that the judge was shown, for a goal: the
    same content costs no second judge call, in a later round or a later run, and a
    kept hit is not lost to a later failing call. The body of each candidate is read
    again in every round, so a long-lived evaluator judges a body that changed anew. A
    label given on a body holds for every snippet of the artifact, also while the body
    does not load any more; with no body so far, the snippet is judged. A hit in
    ``Judgement.relevant`` has the judge's quote, when it gave one and the result came
    without an ``evidence_quote`` of its own, in ``metadata["evidence_quote"]`` and
    the span of the judged content that it copies in ``metadata["evidence_text"]``,
    empty when the quote is not in there. ``Judgement.graded`` is
    keyed by ``artifact_id``; an id found in several sources carries its best
    label. A reply that does not parse, or a judge call that raises, leaves the
    candidate ungraded (logged); when every judge call of a round raises and no
    candidate is kept on a label from an earlier one, the first error is re-raised
    rather than returning an empty round. A round in which a judge call raised is not
    sufficient, so what memory brought is then followed by a search. This evaluator is for labelling a pool, not for
    cheap filtering.
    """
    levels = tuple(levels)
    for name, value in (
        ("unsupported_cap", unsupported_cap),
        ("relevant_level", relevant_level),
    ):
        if value not in levels:
            raise ValueError(f"{name}={value!r} is not one of {list(levels)}")
    keep = levels.index(relevant_level)
    rng = rng if rng is not None else random.Random()
    disclose_kwargs = dict(disclose_kwargs or {})
    state: dict[str, GradedJudge] = {}
    # by (goal, source, artifact_id), then: the digest of what the judge was shown
    memo: dict[tuple[str, str | None, str, str], _Judged] = {}
    # the last label given on a loaded body
    on_body: dict[tuple[str, str | None, str], _Judged] = {}

    def candidate(task: SubTask, hit: Result) -> tuple[str, str | None, str]:
        return task.goal, hit.source, hit.artifact_id

    def load(task: SubTask, hits: Sequence[Result]) -> list[str | None]:
        """The bodies of ``hits``; one that has a label may fail to load."""
        try:
            return _bodies(hits, disclose_level, disclose_kwargs)
        except Exception as error:
            new = [h for h in hits if candidate(task, h) not in on_body]
            if len(new) == len(hits):
                raise
            _log.warning("bodies not read again: %r", error)
            read = iter(load(task, new) if new else ())
            return [None if candidate(task, h) in on_body else next(read) for h in hits]

    def ask(**kwargs: Any) -> Mapping[str, Any] | str:
        if judge is not None:
            return judge(**kwargs)
        if "judge" not in state:
            state["judge"] = _default_graded_judge(prompt, **prompt_function_kwargs)
        return state["judge"](**kwargs)

    def evaluator(task: SubTask, results: Sequence[Result]) -> Judgement:
        hits = best_per_artifact(results)
        verdicts: list[tuple[Result, _Judged]] = []
        errors: list[Exception] = []
        asked = 0
        for hit, body in zip(hits, load(task, hits) if hits else (), strict=True):
            key = candidate(task, hit)
            content = str(body or hit.text)[:max_content_chars]
            memo_key = (*key, _digest(content))
            judged = (
                memo.get(memo_key) if body else on_body.get(key, memo.get(memo_key))
            )
            if judged is not None:
                verdicts.append((hit, judged))
                if body:
                    on_body[key] = judged
                continue
            asked += 1
            shown = list(levels)
            rng.shuffle(shown)
            try:
                reply = ask(
                    goal=task.goal,
                    artifact_id=hit.artifact_id,
                    content=content,
                    levels="\n".join(f"- {lv}" for lv in shown),
                    rubric=rubric,
                )
            except Exception as error:  # the judge itself failed: auth, network, limits
                _log.warning("judge failed on %s: %r", hit.artifact_id, error)
                errors.append(error)
                continue
            try:
                proposed = _parse_label(reply, levels)
            except (ValueError, TypeError, AttributeError) as error:
                _log.warning("unusable judge reply on %s: %s", hit.artifact_id, error)
                continue  # left ungraded: never guess a level
            label = apply_gates(
                proposed,
                content,
                levels=levels,
                unsupported_cap=unsupported_cap,
                require_evidence_quote=require_evidence_quote,
                calibration_offset=calibration_offset,
                min_quote_chars=min_quote_chars,
            )
            quote = proposed.evidence_quote
            judged = _Judged(label, quote, _find_quote(quote, content))
            memo[memo_key] = judged
            if body:
                on_body[key] = judged
            verdicts.append((hit, judged))
        graded: dict[str, GradedLabel] = {}
        for hit, verdict in verdicts:
            aid, label = hit.artifact_id, verdict.label
            if aid not in graded or levels.index(label.level) < levels.index(
                graded[aid].level
            ):
                graded[aid] = label
        relevant = [
            _with_evidence(h, v)
            for h, v in verdicts
            if levels.index(v.label.level) <= keep
        ]
        if errors and len(errors) == asked and not relevant:
            raise errors[0]
        refinement = refine(task, graded) if refine is not None else None
        return Judgement(
            relevant=relevant,
            sufficient=refinement is None and bool(relevant) and not errors,
            refinement=refinement,
            graded=graded,
        )

    return evaluator


def _default_graded_judge(prompt: str, **prompt_function_kwargs: Any) -> GradedJudge:
    """Build the default graded judge on :mod:`oa` (lazy import)."""
    import oa

    return oa.prompt_function(prompt, name="grade_candidate", **prompt_function_kwargs)
