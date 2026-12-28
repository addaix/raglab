"""Tests for the corpus-labeling recipe (raglab#8, part B). Hermetic: a fake retriever and a scripted judge."""

import pytest
from ir import SearchHit

from raglab import Budget
from raglab.recipes import CorpusLabeling, label_corpus

DOCS = {
    "graphy": "A graph library: nodes, edges, traversals.",
    "au": "An async task framework; jobs form a DAG.",
    "layout": "Graph layout algorithms for drawing networks.",
    "decoder": "An audio decoder.",
}
INDEX = {
    "graph data structures": ["graphy", "au"],
    "graph drawing": ["decoder"],
    "network layout algorithms": ["layout"],
}


def _retriever(query, **kw):
    return [SearchHit(aid, "k", 1.0 - i / 10, DOCS[aid], {}) for i, aid in enumerate(INDEX.get(query, []))]


def _judge(*, goal, artifact_id, content, **kw):
    level = {"graphy": "core", "au": "strong", "layout": "core", "decoder": "none"}[artifact_id]
    supported = artifact_id != "au"
    quote = content[:20]
    return {"level": level, "is_about": True, "is_supported": supported, "is_useful": supported, "evidence_quote": quote}


def test_every_facet_is_labelled_and_the_gate_holds():
    result = label_corpus(
        None,
        facets={"structures": "graph data structures", "drawing": "graph drawing"},
        retriever=_retriever,
        judge=_judge,
    )
    assert isinstance(result, CorpusLabeling)
    assert {aid: g.level for aid, g in result.labels.items()} == {
        "graphy": "core",
        "au": "tangential",
        "decoder": "none",
    }
    assert result.labels["graphy"].facet == "structures"
    assert result.coverage["structures"].sufficient
    assert not result.coverage["drawing"].sufficient
    assert result.at_least("strong") == ["graphy"]


def test_a_thin_facet_is_reformulated_and_judged_against_its_own_goal():
    goals_seen = []

    def judge(**kw):
        goals_seen.append(kw["goal"])
        return _judge(**kw)

    result = label_corpus(
        None,
        facets={"drawing": "graph drawing"},
        retriever=_retriever,
        judge=judge,
        reformulate=lambda goal, labels: "network layout algorithms",
        budget=Budget(max_rounds=3),
    )
    assert result.labels["layout"].level == "core"
    assert result.coverage["drawing"].rounds == 2 and result.coverage["drawing"].sufficient
    assert set(goals_seen) == {"graph drawing"}


def test_a_reformulation_that_repeats_itself_stops():
    result = label_corpus(
        None,
        facets=["graph drawing"],
        retriever=_retriever,
        judge=_judge,
        reformulate=lambda goal, labels: goal,
        budget=Budget(max_rounds=5),
    )
    assert result.coverage["graph drawing"].rounds == 1


def test_facets_are_required():
    with pytest.raises(ValueError, match="at least one facet"):
        label_corpus(None, facets=[], retriever=_retriever, judge=_judge)


def test_facets_with_one_goal_are_refused():
    with pytest.raises(ValueError, match="share a goal"):
        label_corpus(None, facets={"x": "same", "y": "same"}, retriever=_retriever, judge=_judge)


def test_no_reformulation_is_asked_for_once_the_rounds_are_spent():
    asked = []

    def reformulate(goal, labels):
        asked.append(goal)
        return f"query {len(asked)}"

    label_corpus(None, facets=["graph drawing"], retriever=_retriever, judge=_judge,
                 reformulate=reformulate, budget=Budget(max_rounds=2))
    assert len(asked) == 1


def test_custom_levels_need_their_own_level_names():
    def judge(**kw):
        return {"level": "hi", "is_about": True, "is_supported": True, "is_useful": True,
                "evidence_quote": kw["content"][:20]}

    with pytest.raises(ValueError, match="unsupported_cap"):
        label_corpus(None, facets=["graph data structures"], retriever=_retriever, judge=judge,
                     levels=("hi", "lo"), coverage_level="hi")
    result = label_corpus(None, facets=["graph data structures"], retriever=_retriever, judge=judge,
                          levels=("hi", "lo"), coverage_level="hi",
                          unsupported_cap="lo", relevant_level="hi")
    assert sorted(result.at_least("hi")) == ["au", "graphy"]


def test_a_judge_that_fails_in_a_later_round_is_counted_and_named():
    def judge(*, artifact_id, **kw):
        if artifact_id == "layout":
            raise OSError("limit reached")
        return _judge(artifact_id=artifact_id, **kw)

    with pytest.warns(UserWarning, match=r"without a label .*structures: 1\b") as caught:
        result = label_corpus(
            None,
            facets={"structures": "graph data structures", "drawing": "graph drawing"},
            retriever=lambda query, **kw: _retriever(query) or _retriever("network layout algorithms"),
            judge=judge,
            reformulate=lambda goal, labels: f"more on {goal}" if "structures" in goal else None,
            min_covered=2,
        )
    assert len(caught) == 1 and "drawing" not in str(caught[0].message)
    thin = result.coverage["structures"]
    assert (thin.judged, thin.covered, thin.rounds, thin.ungraded) == (2, 1, 2, 1)
    assert result.coverage["drawing"].ungraded == 0


def test_a_candidate_that_got_its_label_in_another_round_is_not_counted():
    replies = iter([OSError("limit reached"), None, None])

    def judge(**kw):
        error = next(replies)
        if error:
            raise error
        return _judge(**kw)

    index = {"q": ["decoder", "au"], "again": ["decoder"]}
    result = label_corpus(
        None,
        facets={"f": "q"},
        retriever=lambda query, **kw: [
            SearchHit(aid, "k", 1.0, DOCS[aid], {}) for aid in index[query]
        ],
        judge=judge,
        reformulate=lambda goal, labels: "again",
    )
    assert result.coverage["f"].ungraded == 0 and result.coverage["f"].judged == 2


def test_a_labelling_without_a_failure_does_not_warn():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = label_corpus(
            None, facets=["graph drawing"], retriever=_retriever, judge=_judge
        )
    assert result.coverage["graph drawing"].ungraded == 0


def test_a_label_of_one_facet_does_not_count_for_another():
    def judge(*, goal, artifact_id, **kw):
        if goal == "two" and artifact_id == "graphy":
            raise OSError("limit reached")
        return _judge(goal=goal, artifact_id=artifact_id, **kw)

    with pytest.warns(UserWarning, match=r"\(two: 1\)"):
        result = label_corpus(
            None,
            facets=["one", "two"],
            retriever=lambda query, **kw: _retriever("graph data structures") + _retriever("network layout algorithms"),
            judge=judge,
        )
    assert [result.coverage[f].ungraded for f in ("one", "two")] == [0, 1]


def _down_from(call, calls):
    """The scripted judge, which is down from its ``call``-th call on."""

    def judge(**kw):
        calls.append(kw["artifact_id"])
        if len(calls) >= call:
            raise OSError(f"limit reached at {len(calls)}")
        return _judge(**kw)

    return judge


def test_a_judge_that_is_down_for_a_later_facet_leaves_the_labels():
    calls = []
    with pytest.warns(UserWarning, match=r"reached at 3.*reached at 4.*drawing: 1, layouts: 1\.") as caught:
        result = label_corpus(
            None,
            facets={
                "structures": "graph data structures",
                "drawing": "graph drawing",
                "layouts": "network layout algorithms",
            },
            retriever=_retriever,
            judge=_down_from(3, calls),
            reformulate=lambda goal, labels: f"more on {goal}",
        )
    assert set(result.labels) == {"graphy", "au"} and len(calls) == 4
    assert len(caught) == 1
    assert result.coverage["structures"].sufficient
    for facet in ("drawing", "layouts"):
        c = result.coverage[facet]
        assert (c.judged, c.rounds, c.ungraded, c.sufficient) == (0, 1, 1, False)


def test_a_judge_that_is_down_in_a_later_round_leaves_the_labels_and_asks_no_more():
    calls, asked = [], []

    def reformulate(goal, labels):
        asked.append(goal)
        return ["network layout algorithms", "graph data structures"][len(asked) - 1]

    with pytest.warns(UserWarning, match="reached at 2"):
        result = label_corpus(
            None,
            facets={"drawing": "graph drawing"},
            retriever=_retriever,
            judge=_down_from(2, calls),
            reformulate=reformulate,
            budget=Budget(max_rounds=5),
        )
    assert {aid: g.level for aid, g in result.labels.items()} == {"decoder": "none"}
    assert result.coverage["drawing"].ungraded == 1
    assert calls == ["decoder", "layout"] and len(asked) == 1


def test_a_judge_that_is_down_from_the_start_raises_at_once():
    calls = []
    with pytest.raises(OSError, match="reached at 1"):
        label_corpus(
            None,
            facets=["graph data structures", "graph drawing"],
            retriever=_retriever,
            judge=_down_from(1, calls),
        )
    assert calls == ["graphy", "au"]


def test_a_failed_round_warns_also_when_its_candidates_have_a_label():
    """The second query finds the same artifact, by another snippet."""
    calls, snippets = [], iter(["A graph library.", "Nodes and edges."])
    with pytest.warns(UserWarning, match=r"reached at 2.*Without a label: none\."):
        result = label_corpus(
            None,
            facets={"f": "q"},
            retriever=lambda query, **kw: [
                SearchHit("decoder", "k", 1.0, next(snippets), {})
            ],
            judge=_down_from(2, calls),
            reformulate=lambda goal, labels: "again",
        )
    assert set(result.labels) == {"decoder"} and len(calls) == 2


def test_a_document_that_cannot_be_read_leaves_the_labels_of_other_facets(caplog):
    def loader(metadata):
        if metadata:
            raise ValueError("not a text")

    broken = SearchHit("layout", "k", 1.0, "Graph layout.", {"id": "layout"})

    def retriever(query, **kw):
        return [broken] if "layout" in query else _retriever(query)

    with pytest.warns(UserWarning, match="layouts: ValueError.*layouts: 1"):
        result = label_corpus(
            None,
            facets={
                "structures": "graph data structures",
                "layouts": "network layout algorithms",
            },
            retriever=retriever,
            judge=_judge,
            disclose_kwargs={"loader": loader},
        )
    assert set(result.labels) == {"graphy", "au"} and "not a text" in caplog.text
