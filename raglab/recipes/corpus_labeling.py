"""Label a corpus against a topic, facet by facet, with a graded judge (raglab#8, part B).

:func:`label_corpus` composes existing pieces and adds no orchestrator:

- a planner that emits one :class:`~raglab.agent.SubTask` per **facet** of the
  topic, for broad recall;
- a formulator (identity by default; :func:`raglab.make_llm_formulator` for
  query expansion);
- the graded rubric evaluator (:func:`raglab.make_graded_rubric_evaluator`),
  which judges **every** retrieved candidate on its disclosed content;
- a **coverage** check per facet (enough candidates at ``coverage_level``),
  which, when a facet looks thin and a ``reformulate`` policy is given, emits a
  refinement sub-task: the back-edge of :class:`~raglab.agent.SingleContextAgent`.

The deliverable is a frozen :class:`CorpusLabeling`: each judged artifact's best
:class:`~raglab.agent.GradedLabel` (its ``facet`` set) and each facet's coverage.
Nothing here touches ``ir``; the corpus is read through a retriever
(:func:`ir.as_retriever` by default).
"""

from __future__ import annotations

import logging
import sys
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import ir

from ..agent import (
    Budget,
    Formulator,
    GradedLabel,
    Judgement,
    Query,
    Result,
    Retriever,
    SingleContextAgent,
    SubTask,
    identity_formulator,
    rank_fair_cap,
)
from ..judging import DEFAULT_LEVELS, make_graded_rubric_evaluator

__all__ = ["CorpusLabeling", "FacetCoverage", "label_corpus"]

#: A gap-driven reformulation: ``(facet goal, labels so far) -> a new query, or None``.
Reformulate = Callable[[str, Mapping[str, GradedLabel]], "str | None"]

_log = logging.getLogger(__name__)

#: The registry key the corpus's retriever is registered under.
SOURCE = "corpus"

#: Candidates retrieved per query by the default retriever: labelling wants recall.
DFLT_K = 50


@dataclass(frozen=True)
class FacetCoverage:
    """How well one facet was covered: candidates judged, those at the coverage level, rounds run.

    ``ungraded`` counts the candidates offered to the judge that have no label: its call
    raised, its reply did not parse, or a document of that round could not be read. A
    facet that has some may look thinner than it is.
    """

    facet: str
    judged: int
    covered: int
    rounds: int
    sufficient: bool
    ungraded: int = 0


@dataclass(frozen=True)
class CorpusLabeling:
    """The graded labels of a corpus for one topic, and each facet's coverage."""

    labels: Mapping[str, GradedLabel] = field(default_factory=dict)
    coverage: Mapping[str, FacetCoverage] = field(default_factory=dict)
    levels: tuple[str, ...] = DEFAULT_LEVELS

    def at_least(self, level: str) -> list[str]:
        """The artifact ids labelled ``level`` or better, on the levels they were labelled on."""
        cut = self.levels.index(level)
        return [
            aid for aid, g in self.labels.items() if self.levels.index(g.level) <= cut
        ]


def _facet_goals(facets: Mapping[str, str] | Iterable[str]) -> dict[str, str]:
    goals = dict(facets) if isinstance(facets, Mapping) else {f: f for f in facets}
    if not goals:
        raise ValueError("label_corpus needs at least one facet")
    if len(set(goals.values())) < len(goals):
        raise ValueError(
            f"two facets share a goal: {goals}; give each facet its own goal"
        )
    return goals


def label_corpus(
    corpus: Any,
    *,
    facets: Mapping[str, str] | Iterable[str],
    retriever: Retriever | None = None,
    formulator: Formulator = identity_formulator,
    judge: Callable[..., Any] | None = None,
    reformulate: Reformulate | None = None,
    levels: tuple[str, ...] = DEFAULT_LEVELS,
    coverage_level: str = "strong",
    min_covered: int = 1,
    budget: Budget | None = None,
    k: int = DFLT_K,
    **evaluator_kwargs: Any,
) -> CorpusLabeling:
    """Label ``corpus`` for each of ``facets`` with a graded judge; see the module.

    Args:
        corpus: an ``ir`` corpus or corpus name, read through
            ``ir.as_retriever(corpus, k=k)`` unless ``retriever`` is given.
        facets: the topic's facets, as ``{name: goal}`` or names (a name is its
            own goal). One sub-task each.
        retriever: inject a :data:`~raglab.agent.Retriever` instead (a test
            double, a federated source); ``corpus`` is then not read.
        formulator: the Formulator role (identity, or
            :func:`raglab.make_llm_formulator`).
        judge: the graded judge (built lazily on :mod:`oa` when omitted).
        reformulate: gap-driven reformulation; when a facet has fewer than
            ``min_covered`` labels at ``coverage_level`` it gets a new query, which
            becomes the facet's next sub-task. ``None`` (default): one round each.
        budget: the loop bounds (``max_rounds`` caps the reformulations). ``None``
            (default) judges every candidate that the queries retrieve, with one judge
            call each. A budget's ``max_results_per_task`` holds back what is over it;
            a warning says how many candidates it kept from the judge.
        **evaluator_kwargs: forwarded to
            :func:`~raglab.judging.make_graded_rubric_evaluator` (``rubric``,
            ``calibration_offset``, ``disclose_kwargs``, ``rng``, ...).

    A candidate that the judge fails on has no label; a warning says how many there are
    of each facet, and so does :attr:`FacetCoverage.ungraded`. When every judge call of a
    round fails and the round keeps nothing, or a document of it cannot be read, the
    error is raised if there is no label yet. Else the labels are kept: the candidates of
    that round that have none count as ungraded, a warning names the error, the facet
    gets no new query, and the next facet is tried. An error of the retriever, the
    formulator or ``reformulate`` is raised at any time.
    """
    goals = _facet_goals(facets)
    levels = tuple(levels)
    named = {
        "coverage_level": coverage_level,
        **{
            key: evaluator_kwargs.get(key, default)
            for key, default in (
                ("unsupported_cap", "tangential"),
                ("relevant_level", "uses-tools"),
            )
        },
    }
    for key, value in named.items():
        if value not in levels:
            raise ValueError(
                f"{key}={value!r} is not one of {list(levels)}: with custom levels, "
                "pass coverage_level, unsupported_cap and relevant_level from them"
            )
    cut = levels.index(coverage_level)
    source = retriever if retriever is not None else ir.as_retriever(corpus, k=k)
    facet_of: dict[str, str] = {goal: name for name, goal in goals.items()}
    seen: dict[str, dict[str, GradedLabel]] = {name: {} for name in goals}
    rounds: dict[str, int] = dict.fromkeys(goals, 0)

    def covered(name: str) -> int:
        return sum(levels.index(g.level) <= cut for g in seen[name].values())

    if budget is None:
        budget = Budget(max_results_per_task=sys.maxsize)
    found: list[str] = []  # in the round that is about to be judged, before the budget
    not_judged: dict[str, set[str]] = {name: set() for name in goals}
    offered: dict[str, set[str]] = {name: set() for name in goals}
    failures: dict[str, Exception] = {}  # of a whole round, which ends its facet

    def pool_cap(results: Sequence[Result], limit: int) -> list[Result]:
        found[:] = [h.artifact_id for h in results]
        return rank_fair_cap(results, limit)

    def refine(task: SubTask, name: str) -> SubTask | None:
        if (
            reformulate is None
            or covered(name) >= min_covered
            or rounds[name] >= budget.max_rounds
        ):
            return None  # covered, no policy, or no round left to run a new query in
        query = reformulate(goals[name], dict(seen[name]))
        if not query or query in facet_of:
            return None  # nothing new to ask: stop rather than loop
        facet_of[query] = name
        return SubTask(goal=query, sources=task.sources)

    graded_evaluator = make_graded_rubric_evaluator(
        judge=judge, levels=levels, **evaluator_kwargs
    )

    def evaluator(task: SubTask, results: list[Result]) -> Judgement:
        name = facet_of[task.goal]
        rounds[name] += 1
        not_judged[name].update(found)
        offered[name].update(h.artifact_id for h in results)
        not_judged[name] -= offered[name]
        try:
            judged = graded_evaluator(_as_facet_goal(task, goals[name]), results)
        except Exception as error:
            if not any(seen.values()):
                raise
            _log.warning("facet %s: a whole round failed: %r", name, error)
            failures[name] = error  # the labels so far are paid for: keep them
            return Judgement(relevant=[], sufficient=False)
        for aid, label in judged.graded.items():
            label = replace(label, facet=name)
            best = seen[name].get(aid)
            if best is None or levels.index(label.level) < levels.index(best.level):
                seen[name][aid] = label
        refinement = refine(task, name)
        return replace(judged, sufficient=refinement is None, refinement=refinement)

    def _as_facet_goal(task: SubTask, goal: str) -> SubTask:
        # The judge grades against the facet's goal, whatever query retrieved the pool.
        return task if task.goal == goal else replace(task, goal=goal)

    def planner(query: Query, sources: Mapping[str, Retriever]) -> list[SubTask]:
        return [SubTask(goal=goal, sources=(SOURCE,)) for goal in goals.values()]

    agent = SingleContextAgent(
        sources={SOURCE: source},
        planner=planner,
        formulator=formulator,
        evaluator=evaluator,
        budget=budget,
        pool_cap=pool_cap,
    )
    agent(Query(text=" / ".join(goals.values())))
    ungraded = {name: offered[name] - set(seen[name]) for name in goals}

    def counts(ids_of: Mapping[str, set[str]]) -> str:
        return ", ".join(f"{name}: {len(ids)}" for name, ids in ids_of.items() if ids)

    if failures:
        errors = ", ".join(f"{name}: {error!r}" for name, error in failures.items())
        warnings.warn(
            f"A round failed as a whole ({errors}), so its candidates got no label and "
            f"the facet no new query. Without a label: {counts(ungraded) or 'none'}. The "
            "labels of the other rounds are kept.",
            stacklevel=2,
        )
    elif any(ungraded.values()):
        warnings.warn(
            f"Candidates without a label ({counts(ungraded)}): the judge failed on them, "
            "see the log. Label the corpus again to try them once more.",
            stacklevel=2,
        )
    if any(not_judged.values()):
        warnings.warn(
            f"Candidates retrieved but not judged ({counts(not_judged)}): the budget allows "
            f"{budget.max_results_per_task} per round. Raise budget.max_results_per_task "
            "to label them.",
            stacklevel=2,
        )

    labels: dict[str, GradedLabel] = {}
    for per_facet in seen.values():
        for aid, label in per_facet.items():
            if aid not in labels or levels.index(label.level) < levels.index(
                labels[aid].level
            ):
                labels[aid] = label
    coverage = {
        name: FacetCoverage(
            facet=name,
            judged=len(seen[name]),
            covered=covered(name),
            rounds=rounds[name],
            sufficient=covered(name) >= min_covered,
            ungraded=len(ungraded[name]),
        )
        for name in goals
    }
    return CorpusLabeling(labels=labels, coverage=coverage, levels=levels)
