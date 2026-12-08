"""MultiAgentAgent: the fan-out seams, exercised with fake retrievers and roles."""

import threading

from raglab import (
    Budget,
    Judgement,
    MultiAgentAgent,
    Result,
    SingleContextAgent,
    SubTask,
    make_threaded_dispatch,
    split_by_source,
)


def _source(name, calls=None):
    def retrieve(query, **kwargs):
        if calls is not None:
            calls.append((name, query))
        return [Result(f"{name}-1", "k", 1.0, query)]

    return retrieve


def _ids(hits):
    return sorted(h.artifact_id for h in hits)


def _keep_all(task, results):
    return Judgement(relevant=list(results), sufficient=True)


def test_each_subagent_judges_only_its_own_source():
    pools = []

    def evaluator(task, results):
        pools.append((task.sources, _ids(results)))
        return _keep_all(task, results)

    sources = {n: _source(n) for n in "abc"}
    hits = MultiAgentAgent(sources=sources, evaluator=evaluator)("q")
    assert pools == [(("a",), ["a-1"]), (("b",), ["b-1"]), (("c",), ["c-1"])]
    assert _ids(hits) == _ids(SingleContextAgent(sources=sources)("q"))


def test_one_subagent_loops_back_without_the_others():
    calls = []

    def evaluator(task, results):
        if task.sources == ("a",) and task.goal == "q":
            return Judgement(
                relevant=list(results),
                sufficient=False,
                refinement=SubTask(goal="q2", sources=("a",)),
            )
        return _keep_all(task, results)

    sources = {n: _source(n, calls) for n in "ab"}
    MultiAgentAgent(sources=sources, evaluator=evaluator)("q")
    assert calls == [("a", "q"), ("a", "q2"), ("b", "q")]


def test_max_subagents_takes_from_every_planned_task_in_turn():
    calls = []

    def planner(query, sources):
        return [SubTask(goal=g, sources=tuple(sources)) for g in ("x", "y")]

    agent = MultiAgentAgent(
        sources={n: _source(n, calls) for n in "abc"},
        planner=planner,
        max_subagents=3,
    )
    agent("q")
    assert calls == [("a", "x"), ("a", "y"), ("b", "x")]


def test_threaded_dispatch_runs_subagents_at_once_and_logs_every_round():
    barrier = threading.Barrier(3, timeout=10)

    def retriever(name):
        def retrieve(query, **kwargs):
            barrier.wait()  # passes only if all three are running together
            return _source(name)(query)

        return retrieve

    log = []
    agent = MultiAgentAgent(
        sources={n: retriever(n) for n in "abc"},
        dispatch=make_threaded_dispatch(max_workers=3),
        run_log=log.append,
    )
    assert _ids(agent("q")) == ["a-1", "b-1", "c-1"]
    assert sorted(r.sources for r in log) == [("a",), ("b",), ("c",)]


def test_split_and_dispatch_are_replaceable():
    seen = []

    def dispatch(subagent, tasks):
        seen.extend(tasks)
        return map(subagent, tasks)

    agent = MultiAgentAgent(
        sources={n: _source(n) for n in "ab"},
        split=lambda task: [task],
        dispatch=dispatch,
        budget=Budget(max_rounds=1),
    )
    assert _ids(agent("q")) == ["a-1", "b-1"]
    assert seen == [SubTask(goal="q", sources=("a", "b"))]
    assert split_by_source(seen[0])[1] == SubTask(goal="q", sources=("b",))
