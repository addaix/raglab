"""Tests for the raglab Composable Search Agent foundation (ir_09).

Hermetic: the control loop is exercised with a fake in-memory retriever (no
model, no network); one end-to-end test wires a real ``ir`` corpus via
``ir.as_retriever`` with the light (numpy-only) embedder and an in-memory store.
"""

import warnings

import pytest

import raglab
from ir import SearchHit
from raglab import Budget, Judgement, LowLevelQuery, Query, SubTask, make_search_agent


def _hits(*specs):
    """``(artifact_id, score)`` pairs -> ir.SearchHits (no corpus needed)."""
    return [SearchHit(aid, "k", score, f"text {aid}", {}) for aid, score in specs]


def _fake_retriever(hits):
    """A Retriever that records its calls and returns canned hits."""
    calls = []

    def retrieve(query, **kw):
        calls.append((query, kw))
        return list(hits)

    retrieve.calls = calls
    return retrieve


# ----- value types & protocols --------------------------------------------- #


def test_result_is_ir_searchhit():
    assert raglab.Result is SearchHit


def test_defaults_satisfy_role_protocols():
    assert isinstance(raglab.single_subtask_planner, raglab.Planner)
    assert isinstance(raglab.identity_formulator, raglab.Formulator)
    assert isinstance(raglab.passthrough_evaluator, raglab.Evaluator)
    assert isinstance(raglab.score_reranker, raglab.Reranker)
    assert isinstance(raglab.rrf_reranker, raglab.Reranker)
    assert isinstance(raglab.make_rrf_reranker(), raglab.Reranker)
    assert isinstance(raglab.identity_citer, raglab.Citer)


# ----- the thin-slice loop (no LLM) ----------------------------------------- #


def test_make_search_agent_thin_slice_runs():
    sources = {"s": _fake_retriever(_hits(("a", 0.9), ("b", 0.5)))}
    results = make_search_agent(sources)("anything")
    assert [r.artifact_id for r in results] == ["a", "b"]


def test_query_string_or_object_equivalent():
    sources = {"s": _fake_retriever(_hits(("a", 0.9)))}
    agent = make_search_agent(sources)
    assert agent("q") == agent(Query(text="q"))


def test_cross_source_merge_is_rank_based_not_score_based():
    # Two sources' raw scores live on different scales, so the default fan-in
    # (rrf_reranker) fuses by per-source rank: both hits are rank 1 in their own
    # source, and the tie breaks by source order — never by the (incomparable)
    # raw scores. For a raw-score merge, inject score_reranker explicitly.
    sources = {
        "s1": _fake_retriever(_hits(("a", 0.3))),
        "s2": _fake_retriever(_hits(("b", 0.9))),
    }
    results = make_search_agent(sources)("q")
    assert [r.artifact_id for r in results] == ["a", "b"]  # source order, not score
    by_score = make_search_agent(sources, reranker=raglab.score_reranker)("q")
    assert [r.artifact_id for r in by_score] == ["b", "a"]  # the explicit opt-in


def test_final_results_have_no_duplicate_artifacts():
    # An artifact re-retrieved across back-edge rounds collapses to its best score.
    retr = _fake_retriever(_hits(("a", 0.9), ("b", 0.4)))
    rounds = {"n": 0}

    def refining(task, results):
        rounds["n"] += 1
        if rounds["n"] < 2:
            return Judgement(
                list(results),
                sufficient=False,
                refinement=SubTask(task.goal, task.sources),
            )
        return Judgement(list(results), sufficient=True)

    ids = [
        r.artifact_id for r in make_search_agent({"s": retr}, evaluator=refining)("q")
    ]
    assert ids == ["a", "b"]  # best score per artifact, descending
    assert len(ids) == len(set(ids))  # the re-query did not duplicate artifacts


def test_passthrough_evaluator_does_not_loop():
    retr = _fake_retriever(_hits(("a", 0.9)))
    make_search_agent({"s": retr})("q")
    assert len(retr.calls) == 1  # one round only


def test_formulator_fan_out_issues_each_query():
    retr = _fake_retriever(_hits(("a", 0.9)))

    def multi(task, source):
        return [
            LowLevelQuery(source, task.goal),
            LowLevelQuery(source, task.goal + " alt"),
        ]

    make_search_agent({"s": retr}, formulator=multi)("q")
    assert len(retr.calls) == 2


def test_unknown_source_is_skipped_not_an_error():
    retr = _fake_retriever(_hits(("a", 0.9)))

    def planner(query, sources):
        return [SubTask(query.text, ("s", "missing"))]

    results = make_search_agent({"s": retr}, planner=planner)("q")
    assert [r.artifact_id for r in results] == ["a"]


# ----- the back-edge (the property that makes it an agent) ------------------ #


def test_back_edge_reformulates_until_sufficient():
    retr = _fake_retriever(_hits(("a", 0.9)))
    rounds = {"n": 0}

    def refining_evaluator(task, results):
        rounds["n"] += 1
        if rounds["n"] < 2:  # first round: not enough, re-query (back-edge)
            return Judgement(
                relevant=list(results),
                sufficient=False,
                refinement=SubTask(goal=task.goal + " more", sources=task.sources),
            )
        return Judgement(relevant=list(results), sufficient=True)

    make_search_agent({"s": retr}, evaluator=refining_evaluator)("q")
    assert rounds["n"] == 2  # looped once via the back-edge
    assert len(retr.calls) == 2


def test_budget_bounds_a_never_sufficient_loop():
    retr = _fake_retriever(_hits(("a", 0.9)))

    def never_sufficient(task, results):
        return Judgement(
            relevant=list(results),
            sufficient=False,
            refinement=SubTask(task.goal, task.sources),
        )

    make_search_agent(
        {"s": retr}, evaluator=never_sufficient, budget=Budget(max_rounds=3)
    )("q")
    assert len(retr.calls) == 3  # exactly max_rounds — the safety net holds


def test_budget_caps_results_per_task_seen_by_evaluator():
    retr = _fake_retriever(_hits(*[(f"a{i}", 1.0 - i / 100) for i in range(20)]))
    seen = {}

    def evaluator(task, results):
        seen["n"] = len(results)
        return Judgement(list(results), sufficient=True)

    make_search_agent(
        {"s": retr}, evaluator=evaluator, budget=Budget(max_results_per_task=5)
    )("q")
    assert seen["n"] == 5  # the evaluator sees at most max_results_per_task


def test_budget_caps_sources_per_task():
    retrs = {f"s{i}": _fake_retriever(_hits((f"a{i}", 0.5))) for i in range(6)}
    make_search_agent(retrs, budget=Budget(max_sources_per_task=2))("q")
    assert sum(1 for r in retrs.values() if r.calls) == 2  # only first 2 sources hit


# ----- end-to-end over a REAL ir corpus (hermetic: light embedder) ---------- #


def test_agent_over_real_ir_corpus():
    import ir
    from ir.store import CorpusStore

    docs = {
        "deploy": "deploy the app to the server with systemd units",
        "embed": "embed text with a model and cache the vectors",
        "search": "vector similarity search with metadata filters",
    }
    corpus = ir.build(
        ir.CorpusSource.from_mapping(docs, name="t", strategy=ir.WholeText()),
        store=CorpusStore.memory(),
        embedder="light",
    )
    agent = make_search_agent({"t": ir.as_retriever(corpus, k=3)})
    results = agent("deploy the app to the server")
    assert results
    assert results[0].artifact_id == "deploy"
    assert isinstance(results[0], SearchHit)
    results[0].to_dict()  # the substrate edge is serialization-clean


# ----- run-log (raglab#6) --------------------------------------------------- #


def test_run_log_records_each_round_json_clean():
    import json

    retriever = _fake_retriever(_hits(("a", 0.9), ("b", 0.4)))
    refine = SubTask(goal="better q", sources=("s",))
    verdicts = iter(
        [
            Judgement(relevant=_hits(("a", 0.9)), sufficient=False, refinement=refine),
            Judgement(relevant=_hits(("a", 0.9), ("b", 0.4)), sufficient=True),
        ]
    )
    log = []
    agent = make_search_agent(
        {"s": retriever},
        evaluator=lambda task, pool: next(verdicts),
        run_log=log.append,
    )
    agent("q")
    assert [(r.purpose, r.round, r.goal, r.sufficient, r.refinement) for r in log] == [
        ("q", 0, "q", False, "better q"),
        ("q", 1, "better q", True, None),
    ]
    assert [h.artifact_id for h in log[1].committed] == ["a", "b"]
    d = json.loads(json.dumps(log[0].to_dict()))
    assert d["committed"][0]["score"] == 0.9  # raw magnitude, not a fused score
    assert isinstance(raglab.make_search_agent({}).run_log, type(None))


def test_run_log_does_not_change_results():
    hits = _hits(("a", 0.9), ("b", 0.4))
    plain = make_search_agent({"s": _fake_retriever(hits)})("q")
    logged = make_search_agent({"s": _fake_retriever(hits)}, run_log=[].append)("q")
    assert plain == logged


def test_sources_beyond_the_budget_are_named_in_a_warning():
    retrs = {f"s{i}": _fake_retriever(_hits((f"a{i}", 0.5))) for i in range(6)}
    with pytest.warns(UserWarning, match=r"not searched: s4, s5\. Raise budget"):
        results = make_search_agent(retrs)("q")
    assert {r.artifact_id for r in results} == {"a0", "a1", "a2", "a3"}


def test_sources_within_the_budget_are_all_searched_without_a_warning():
    retrs = {f"s{i}": _fake_retriever(_hits((f"a{i}", 0.5))) for i in range(6)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results = make_search_agent(retrs, budget=Budget(max_sources_per_task=6))("q")
    assert {r.artifact_id for r in results} == {f"a{i}" for i in range(6)}


def test_an_unknown_source_takes_no_slot():
    retrs = {n: _fake_retriever(_hits((n, 0.5))) for n in "ab"}

    def planner(query, sources):
        return [SubTask(goal=query.text, sources=("ghost", "a", "b"))]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        agent = make_search_agent(
            retrs, planner=planner, budget=Budget(max_sources_per_task=2)
        )
        assert {r.artifact_id for r in agent("q")} == {"a", "b"}


def test_subagents_say_which_sources_they_leave_out():
    from raglab.multi import MultiAgentAgent

    retrs = {n: _fake_retriever(_hits((n, 0.5))) for n in "abc"}
    agent = MultiAgentAgent(sources=retrs, budget=Budget(max_sources_per_task=2))
    with pytest.warns(UserWarning, match=r"not searched: c\. Raise budget"):
        assert {r.artifact_id for r in agent("q")} == {"a", "b"}


def test_subagents_beyond_the_limit_are_named_too():
    from raglab.multi import MultiAgentAgent

    retrs = {f"s{i}": _fake_retriever(_hits((f"a{i}", 0.5))) for i in range(4)}
    agent = MultiAgentAgent(
        sources=retrs, budget=Budget(max_sources_per_task=4), max_subagents=3
    )
    with pytest.warns(UserWarning, match=r"not searched: s3\. Raise max_subagents"):
        assert {r.artifact_id for r in agent("q")} == {"a0", "a1", "a2"}


def test_one_warning_a_search_shown_where_it_was_asked_for():
    retrs = {f"s{i}": _fake_retriever(_hits((f"a{i}", 0.5))) for i in range(5)}

    def again(task, pool):
        return Judgement(relevant=tuple(pool), sufficient=False, refinement=task)

    rounds = []
    agent = make_search_agent(retrs, evaluator=again, run_log=rounds.append)
    with pytest.warns(UserWarning) as caught:
        agent("q")
    assert [w.filename for w in caught] == [__file__]
    # and the record names what was searched
    assert [r.sources for r in rounds] == [("s0", "s1", "s2", "s3")] * 3


@pytest.mark.parametrize("limit", [2, None])
def test_no_warning_about_a_source_that_is_searched(limit):
    retrs = {n: _fake_retriever(_hits((n, 0.5))) for n in "ab"}

    def planner(query, sources):
        return [SubTask(goal=query.text, sources=("a", "b", "a"))]

    budget = Budget(max_sources_per_task=limit)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        agent = make_search_agent(retrs, planner=planner, budget=budget)
        assert {r.artifact_id for r in agent("q")} == {"a", "b"}


def test_only_the_sources_that_are_searched_are_opened():
    from collections.abc import Mapping

    class Lazy(Mapping):
        """Like ``ir.retrievers()``: looking a name up opens the corpus."""

        opened = []

        def __getitem__(self, name):
            self.opened.append(name)
            if name == "s5":
                raise OSError("cannot be opened")
            return _fake_retriever(_hits((name, 0.5)))

        def __iter__(self):
            return iter(f"s{i}" for i in range(6))

        def __len__(self):
            return 6

    with pytest.warns(UserWarning, match="not searched: s4, s5"):
        make_search_agent(Lazy())("q")
    assert Lazy.opened == ["s0", "s1", "s2", "s3"]


def test_a_source_that_another_sub_task_searches_is_not_named():
    retrs = {n: _fake_retriever(_hits((n, 0.5))) for n in "abc"}

    def planner(query, sources):
        return [SubTask(goal="1", sources=("a", "b", "c")), SubTask(goal="2", sources=("c",))]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        budget = Budget(max_sources_per_task=2)
        make_search_agent(retrs, planner=planner, budget=budget)("q")


def test_a_source_set_to_none_is_skipped():
    agent = make_search_agent({"a": _fake_retriever(_hits(("a", 0.5))), "off": None})
    assert [r.artifact_id for r in agent("q")] == ["a"]
