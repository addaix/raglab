"""Multi-agent orchestration: one subagent per sub-task and source (ir_09 §7).

:class:`MultiAgentAgent` is a :class:`~raglab.agent.SingleContextAgent` with another
way of running the plan. Each *subagent* is the same loop (formulate, retrieve,
evaluate, back-edge) over its own narrower sub-task, with its own pool and its own
:class:`~raglab.agent.Budget`; the fan-in reranker and citer are unchanged. The two
things that make it "multi" are injected:

- ``split`` turns one planned sub-task into the sub-tasks given to subagents
  (default: one per source);
- ``dispatch`` runs the subagents (default: in turn, in this thread;
  :func:`make_threaded_dispatch` runs them concurrently).

It costs more than the single loop: an LLM formulator or evaluator is called once per
subagent per round instead of once per round (ir_09 §7 puts agentic fan-out near 15x
the tokens of a chat). Use it when a query is broad enough to pay for that.

>>> from raglab import Result
>>> def source(name):
...     return lambda query, **kwargs: [Result(name, "k", 1.0, query)]
>>> agent = MultiAgentAgent(sources={n: source(n) for n in ("a", "b")})
>>> sorted(hit.artifact_id for hit in agent("q"))
['a', 'b']
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import chain, zip_longest

from .agent import (
    Result,
    RoundRecord,
    SingleContextAgent,
    SubTask,
    _warn_left_out,
)

__all__ = [
    "MultiAgentAgent",
    "Splitter",
    "Dispatch",
    "split_by_source",
    "make_threaded_dispatch",
]

#: most subagents one query may start: the bound on what a broad plan can cost
DFLT_MAX_SUBAGENTS = 8

#: ``planned sub-task -> the sub-tasks its subagents run``
Splitter = Callable[[SubTask], Sequence[SubTask]]
#: ``(subagent, sub-tasks) -> what each kept, in the order of the sub-tasks``
Dispatch = Callable[
    [Callable[[SubTask], list[Result]], Sequence[SubTask]], Iterable[list[Result]]
]


def split_by_source(task: SubTask) -> list[SubTask]:
    """One sub-task per source of *task*, all with its goal (the default split)."""
    return [SubTask(goal=task.goal, sources=(source,)) for source in task.sources]


def make_threaded_dispatch(*, max_workers: int | None = None) -> Dispatch:
    """A :data:`Dispatch` running subagents concurrently in threads.

    Opt-in because every role and retriever is then called from several threads at
    once: they must allow it (a ``sqlite3`` connection made in one thread, for one,
    does not). The agent itself serialises its ``run_log`` and ``memory`` calls.
    A subagent's error is raised once the others have finished (the first in task
    order, as ``Executor.map`` does).
    """

    def dispatch(subagent, tasks):
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(subagent, tasks))

    return dispatch


@dataclass
class MultiAgentAgent(SingleContextAgent):
    """Fan the plan out to subagents, one per sub-task and source.

    Takes everything :class:`~raglab.agent.SingleContextAgent` takes, plus ``split``,
    ``dispatch`` and ``max_subagents``. A planned sub-task is first narrowed to the
    registered sources, at most ``budget.max_sources_per_task`` of them (as in the
    single loop), then split. When the plan splits into more than ``max_subagents``,
    they are taken from each planned sub-task in turn (so a late sub-task is not the
    only one cut) and the rest are not run; a warning names their sources. ``max_rounds`` and ``max_results_per_task``
    bound each subagent separately.

    A ``memory`` is read once per goal, before any subagent starts, so that a subagent
    never recalls what a sibling just kept; each one is offered the recalled hits of
    its own sources (by ``hit.source``: a hit stamped with a name that is not a source
    of the plan is not offered).
    """

    split: Splitter = split_by_source
    dispatch: Dispatch = map
    max_subagents: int = DFLT_MAX_SUBAGENTS
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def __post_init__(self):
        if self.max_subagents < 1:
            raise ValueError(f"max_subagents must be at least 1: {self.max_subagents}")

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "_lock"}

    def __setstate__(self, state):
        vars(self).update(state, _lock=threading.Lock())

    def _subtasks(self, tasks: Sequence[SubTask]) -> list[SubTask]:
        """What the subagents will run: the plan, narrowed, split and capped."""

        def parts(task):
            narrowed = replace(task, sources=self._sources_to_search(task))
            # a task that splits into nothing still gets its (empty) round on record
            return self.split(narrowed) or [narrowed]

        skipped = object()
        turns = zip_longest(*map(parts, tasks), fillvalue=skipped)
        subtasks = [t for t in chain.from_iterable(turns) if t is not skipped]
        run, not_run = subtasks[: self.max_subagents], subtasks[self.max_subagents :]
        searched = {s for t in run for s in t.sources}
        cut = dict.fromkeys(s for t in not_run for s in t.sources if s not in searched)
        for sources, limit in (
            (self._left_out(tasks), "budget.max_sources_per_task"),
            (list(cut), "max_subagents"),
        ):
            _warn_left_out(sources, limit=limit, stacklevel=5)
        return run

    def _gather(self, tasks: Sequence[SubTask]) -> list[Result]:
        subtasks = self._subtasks(tasks)
        recalled = {
            goal: list(self._recall(goal))
            for goal in dict.fromkeys(t.goal for t in subtasks)
        }

        def subagent(task: SubTask) -> list[Result]:
            offered = [h for h in recalled[task.goal] if h.source in task.sources]
            return self._run_task(task, recalled=offered)

        return list(chain.from_iterable(self.dispatch(subagent, subtasks)))

    def _record(self, record: RoundRecord) -> None:
        with self._lock:
            super()._record(record)
