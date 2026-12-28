"""The recall round: a refusal is kept, and only what a sweep added is journaled."""

import json
from dataclasses import replace

import numpy as np
import pytest
from ir import SearchHit

from raglab import (
    Judgement,
    MultiAgentAgent,
    PurposeStore,
    SubTask,
    make_graded_rubric_evaluator,
    make_llm_evaluator,
    make_search_agent,
)
from raglab.memory import ExtractionUnit


def _hit(aid, score=0.9, source="s"):
    return SearchHit(aid, "k", score, f"text {aid}", {}, source)


def _retriever(*hits):
    calls = []

    def retrieve(query, **kw):
        calls.append(query)
        return list(hits)

    retrieve.calls = calls
    return retrieve


def _store(purpose, *aids, at=1.0, now=100.0, **kwargs):
    store = PurposeStore(clock=lambda: now, **kwargs)
    store.write(purpose, [ExtractionUnit(purpose, _hit(a).to_dict(), at) for a in aids])
    return store


def _dates(store, purpose):
    """``{artifact_id: recorded_at}`` of the units kept under exactly ``purpose``."""
    records = {r["purpose"]: r["units"] for r in store.backend.values()}
    return {u["hit"]["artifact_id"]: u["recorded_at"] for u in records.get(purpose, [])}


def _keep_all(sufficient_at):
    """Keeps the whole pool; sufficient once it holds ``sufficient_at`` hits."""

    def evaluator(task, pool):
        return Judgement(relevant=list(pool), sufficient=len(pool) >= sufficient_at)

    return evaluator


# ----- a refusal without a new question -------------------------------------- #


@pytest.mark.parametrize(
    "reply", [(False, None), (False, ""), "INSUFFICIENT", "INSUFFICIENT: try x"]
)
def test_not_enough_stays_not_enough_without_a_new_question(reply):
    evaluator = make_llm_evaluator(judge=lambda **kw: reply)
    judged = evaluator(SubTask("g", ("s",)), [_hit("a")])
    assert (judged.sufficient, judged.refinement) == (False, None)


def test_refused_memories_are_followed_by_a_search():
    retriever, log = _retriever(_hit("b", 0.95)), []
    replies = iter(["INSUFFICIENT: try x", "SUFFICIENT"])
    agent = make_search_agent(
        {"s": retriever},
        evaluator=make_llm_evaluator(judge=lambda **kw: next(replies)),
        memory=_store("q", "a"),
        run_log=log.append,
    )
    assert "b" in [h.artifact_id for h in agent("q")]
    assert retriever.calls == ["q"]
    assert [(r.round, r.sufficient) for r in log] == [(-1, False), (0, True)]


def test_a_refusal_without_a_new_question_still_ends_the_sweep():
    retriever, log = _retriever(_hit("a")), []
    evaluator = make_llm_evaluator(judge=lambda **kw: "INSUFFICIENT")
    make_search_agent({"s": retriever}, evaluator=evaluator, run_log=log.append)("q")
    assert retriever.calls == ["q"]
    assert [r.sufficient for r in log] == [False]


def test_memories_graded_irrelevant_are_followed_by_a_search():
    retriever = _retriever(_hit("b"))

    def judge(*, artifact_id, **kw):
        level = "Highly relevant" if artifact_id == "b" else "Irrelevant"
        flags = dict.fromkeys(("is_about", "is_supported", "is_useful"), True)
        return {"level": level, **flags, "evidence_quote": "text b"}

    evaluator = make_graded_rubric_evaluator(
        judge=judge,
        levels=("Highly relevant", "Irrelevant"),
        relevant_level="Highly relevant",
        unsupported_cap="Irrelevant",
        min_quote_chars=1,
    )
    agent = make_search_agent(
        {"s": retriever}, evaluator=evaluator, memory=_store("q", "a")
    )
    assert [h.artifact_id for h in agent("q")] == ["b"]


# ----- what is journaled ------------------------------------------------------ #


def test_a_recalled_hit_keeps_its_date_when_a_sweep_adds_another():
    store = _store("q", "old")
    agent = make_search_agent(
        {"s": _retriever(_hit("new"))}, evaluator=_keep_all(2), memory=store
    )
    assert {h.artifact_id for h in agent("q")} == {"old", "new"}
    assert _dates(store, "q") == {"old": 1.0, "new": 100.0}


def test_a_related_purpose_s_hit_is_not_copied():
    store = _store("cats", "old", embedder=lambda text: [1.0])  # all are related
    agent = make_search_agent(
        {"s": _retriever(_hit("new"))}, evaluator=_keep_all(2), memory=store
    )
    agent("dogs")
    assert _dates(store, "dogs") == {"new": 100.0}
    assert _dates(store, "cats") == {"old": 1.0}


def test_nothing_is_written_when_the_sweep_adds_nothing():
    store = _store("cats", "old", embedder=lambda text: [1.0])
    make_search_agent({"s": _retriever()}, evaluator=_keep_all(2), memory=store)("dogs")
    assert list(store) == ["cats"]


def test_a_recalled_hit_stays_recalled_over_several_rounds():
    store, log = _store("q", "old"), []

    def evaluator(task, pool):
        again = SubTask(task.goal + " more", task.sources)
        return Judgement(relevant=list(pool), sufficient=False, refinement=again)

    agent = make_search_agent(
        {"s": _retriever(_hit("new"))},
        evaluator=evaluator,
        memory=store,
        run_log=log.append,
    )
    agent("q")
    assert len(log) == 4  # recall, then three rounds
    assert _dates(store, "q") == {"old": 1.0, "new": 100.0}


def test_a_memory_that_was_dropped_then_found_again_is_a_new_find():
    store = _store("q", "a")
    verdicts = iter([[], ["a"]])  # refused from memory, kept from the sweep

    def evaluator(task, pool):
        keep = next(verdicts)
        kept = [h for h in pool if h.artifact_id in keep]
        return Judgement(relevant=kept, sufficient=bool(kept))

    make_search_agent({"s": _retriever(_hit("a"))}, evaluator=evaluator, memory=store)(
        "q"
    )
    assert _dates(store, "q") == {"a": 100.0}


def test_a_memory_that_the_sweep_finds_too_is_journaled_as_found_today():
    store, log = _store("cats", "a", embedder=lambda text: [1.0]), []
    agent = make_search_agent(
        {"s": _retriever(_hit("a"))},
        evaluator=_keep_all(2),
        memory=store,
        run_log=log.append,
    )
    assert [h.artifact_id for h in agent("dogs")] == ["a"]
    assert _dates(store, "dogs") == {"a": 100.0} and _dates(store, "cats") == {"a": 1.0}
    assert [len(r.recalled) for r in log] == [1, 0]


def test_the_record_names_what_came_from_memory():
    log = []
    make_search_agent(
        {"s": _retriever(_hit("new"))},
        evaluator=_keep_all(2),
        memory=_store("q", "old"),
        run_log=log.append,
    )("q")
    assert [[h.artifact_id for h in r.recalled] for r in log] == [["old"], ["old"]]
    dumped = json.loads(json.dumps(log[1].to_dict()))
    assert [h["artifact_id"] for h in dumped["recalled"]] == ["old"]


def test_subagents_journal_only_what_they_swept():
    store = _store("q", "old")
    agent = MultiAgentAgent(
        {"s": _retriever(_hit("new")), "t": _retriever(_hit("other", source="t"))},
        evaluator=_keep_all(2),
        memory=store,
    )
    agent("q")
    assert _dates(store, "q") == {"old": 1.0, "new": 100.0, "other": 100.0}


# ----- a text that changed since it was remembered ---------------------------- #


def _text(text, aid="a", score=0.9):
    return SearchHit(aid, "k", score, text, {}, "s")


def _remembering(purpose, *hits):
    store = PurposeStore(clock=lambda: 100.0)
    store.write(purpose, [ExtractionUnit(purpose, h.to_dict(), 1.0) for h in hits])
    return store


def _texts(store, purpose):
    """``{artifact_id: text}`` of the units kept under exactly ``purpose``."""
    records = {r["purpose"]: r["units"] for r in store.backend.values()}
    return {u["hit"]["artifact_id"]: u["hit"]["text"] for u in records.get(purpose, [])}


def test_today_s_text_takes_the_place_of_the_remembered_one():
    store, log, pools = _remembering("q", _text("OLD: no answer")), [], []

    def evaluator(task, pool):
        pools.append([h.text for h in pool])
        answered = [h for h in pool if "NEW" in h.text]
        return Judgement(relevant=answered or list(pool), sufficient=bool(answered))

    agent = make_search_agent(
        {"s": _retriever(_text("NEW: part", score=0.5), _text("NEW: the answer"))},
        evaluator=evaluator,
        memory=store,
        run_log=log.append,
    )
    assert [h.text for h in agent("q")] == ["NEW: the answer"]
    assert pools == [["OLD: no answer"], ["NEW: the answer"]]
    assert _texts(store, "q") == {"a": "NEW: the answer"}
    assert _dates(store, "q") == {"a": 100.0} and log[-1].recalled == ()


def test_a_remembered_text_that_the_sweep_still_finds_stays():
    store = _remembering("q", _text("one part", score=0.4))
    found = _retriever(_text("another part", score=0.9), _text("one part", score=0.4))
    agent = make_search_agent({"s": found}, evaluator=_keep_all(2), memory=store)
    assert [h.text for h in agent("q")] == ["one part"]


def test_today_s_text_needs_no_free_place_in_the_budget():
    from raglab import Budget

    store = _remembering("q", _text("OLD", score=0.1))
    agent = make_search_agent(
        {"s": _retriever(_text("NEW", score=0.1), _hit("b", 0.9), _hit("c", 0.8))},
        evaluator=_keep_all(9),
        memory=store,
        budget=Budget(max_results_per_task=2, max_rounds=1),
    )
    assert {h.text for h in agent("q")} == {"NEW", "text b"}


def test_a_later_round_s_other_part_does_not_replace_what_this_run_kept():
    parts = iter([[_text("first part", score=0.4)], [_text("second part")]])

    def evaluator(task, pool):
        again = SubTask(task.goal + " more", task.sources)
        return Judgement(relevant=list(pool), sufficient=False, refinement=again)

    from raglab import Budget

    agent = make_search_agent(
        {"s": lambda query, **kw: next(parts)},
        evaluator=evaluator,
        budget=Budget(max_rounds=2),
    )
    assert [h.text for h in agent("q")] == ["first part"]


def _content_judge(judged):
    """Grades by the content alone, noting each one it is shown in ``judged``."""

    def judge(*, content, **kw):
        judged.append(content)
        level = "core" if "answer:" in content else "none"
        flags = dict.fromkeys(("is_about", "is_supported", "is_useful"), True)
        return {"level": level, **flags, "evidence_quote": content}

    return judge


def test_a_changed_text_is_judged_again_and_an_unchanged_one_is_not():
    judged = []
    evaluator = make_graded_rubric_evaluator(
        judge=_content_judge(judged), relevant_level="none"
    )
    old, new = _text("OLD: nothing here"), _text("NEW answer: here")
    levels = [
        evaluator(SubTask("q", ("s",)), [hit]).graded["a"].level
        for hit in (old, new, old, new)
    ]
    assert levels == ["none", "core", "none", "core"]
    assert judged == [old.text, new.text]


def test_a_remembered_label_does_not_go_on_today_s_text():
    judged = []
    evaluator = make_graded_rubric_evaluator(judge=_content_judge(judged))
    store = _remembering("q", _text("OLD: nothing here"))
    agent = make_search_agent(
        {"s": _retriever(_text("NEW answer: here"))}, evaluator=evaluator, memory=store
    )
    assert [h.text for h in agent("q")] == ["NEW answer: here"]
    assert judged == ["OLD: nothing here", "NEW answer: here"]


@pytest.mark.parametrize("first", ["one part", "the body"])  # it may be all of it
def test_a_label_given_on_a_body_holds_for_every_snippet(first):
    judged, loads = [], iter(["the body"])  # it loads only once
    evaluator = make_graded_rubric_evaluator(
        judge=_content_judge(judged),
        relevant_level="none",
        disclose_kwargs={"loader": lambda metadata: next(loads)},
    )
    for snippet in (first, "another part"):
        judgement = evaluator(SubTask("q", ("s",)), [_text(snippet)])
        assert [h.text for h in judgement.relevant] == [snippet]
    assert judged == ["the body"]


@pytest.mark.parametrize("nothing", ["", None])
def test_a_label_given_on_no_text_does_not_hold_for_a_later_one(nothing):
    judged = []
    evaluator = make_graded_rubric_evaluator(
        judge=_content_judge(judged), relevant_level="none"
    )
    task = SubTask("q", ("s",))
    evaluator(task, [_text(nothing)])
    assert evaluator(task, [_text("NEW answer: here")]).graded["a"].level == "core"


@pytest.mark.parametrize("nan", [None, float("nan")])
def test_today_s_best_copy_is_one_with_a_score(nan):
    store = _remembering("q", _text("OLD"))
    copies = _retriever(_text("NEW, unscored", score=nan), _text("NEW", score=0.9))
    seen = []

    def evaluator(task, pool):
        seen.append([h.text for h in pool])
        return Judgement(relevant=list(pool), sufficient=len(seen) > 1)

    make_search_agent({"s": copies}, evaluator=evaluator, memory=store)("q")
    assert seen == [["OLD"], ["NEW"]]


@pytest.mark.parametrize("text", ["", None])
def test_a_copy_without_a_text_replaces_nothing(text):
    store = _remembering("q", _text("OLD"))
    agent = make_search_agent(
        {"s": _retriever(_text(text))}, evaluator=_keep_all(2), memory=store
    )
    assert [h.text for h in agent("q")] == ["OLD"]
    assert _texts(store, "q") == {"a": "OLD"}


def test_a_failing_judge_does_not_lose_what_has_a_label():
    """Two are remembered and only one changed: its judge call fails, the other is kept."""

    def judge(*, content, **kw):
        if "NEW" in content:
            raise OSError("limit reached")
        return _content_judge([])(content=content)

    evaluator = make_graded_rubric_evaluator(judge=judge)
    task = SubTask("q", ("s",))
    b = replace(_hit("b"), text="answer: b")
    evaluator(task, [_text("answer: OLD"), b])
    judged = evaluator(task, [_text("NEW answer: x"), b])
    assert [h.artifact_id for h in judged.relevant] == ["b"] and set(judged.graded) == {"b"}
    with pytest.raises(OSError):  # nothing in this round has a label
        evaluator(task, [_text("NEW answer: x")])
    evaluator(task, [c := replace(_hit("c"), text="nothing here")])  # a label that keeps nothing
    with pytest.raises(OSError):
        evaluator(task, [_text("NEW answer: x"), c])


def test_an_error_beside_a_reply_that_does_not_parse_is_no_outage():
    def judge(*, content, **kw):
        if "a" in content:
            raise OSError("limit reached")
        return "no label"

    evaluator = make_graded_rubric_evaluator(judge=judge)
    hits = [replace(_hit(aid), text=aid) for aid in ("a", "b")]
    assert evaluator(SubTask("q", ("s",)), hits).relevant == []


# ----- one copy of today's, with a score, and only a text renews a date ------- #


class _Parts:
    """A memory that recalls several parts of one artifact."""

    def __init__(self, *hits):
        self.hits = hits

    def recall_hits(self, purpose):
        return list(self.hits)

    def __call__(self, record):
        pass


@pytest.mark.parametrize(
    "found, texts",
    [
        (["new"], ["new"]),  # both parts changed
        (["part 1"], ["part 1"]),  # one still stands, and is what the sweep found
        (["part 1", "part 2"], ["part 1", "part 2"]),
    ],
)
def test_today_s_copy_is_there_once(found, texts):
    seen = []

    def evaluator(task, pool):
        seen.append([h.text for h in pool])
        return Judgement(relevant=list(pool), sufficient=len(seen) > 1)

    memory = _Parts(_text("part 1"), _text("part 2"))
    sources = {"s": _retriever(*map(_text, found))}

    def every_part(hits, limit):  # the default keeps one
        return list(hits)[:limit]

    make_search_agent(
        sources, evaluator=evaluator, memory=memory, pool_cap=every_part
    )("q")
    assert seen == [["part 1", "part 2"], texts]


@pytest.mark.parametrize(
    "score, expected",
    [(None, 0.7), (float("nan"), 0.7), (0.0, 0.0), (-1.0, -1.0), (np.float32(0.5), 0.5)],
)
def test_a_copy_without_a_score_gets_the_remembered_one(score, expected):
    store = _remembering("q", _text("old", score=0.7))
    sources = {"s": _retriever(_text("new", score=score))}
    agent = make_search_agent(sources, evaluator=_keep_all(2), memory=store)
    (hit,) = agent("q")
    assert (hit.text, hit.score) == ("new", expected)


def test_a_copy_without_a_score_gets_the_best_of_the_remembered_parts():
    memory = _Parts(
        _text("part 1", score=0.2),
        _text("part 2", score=0.9),
        _text("part 3", score=0.5),
        _text("other", "b", score=0.95),
    )
    sources = {"s": _retriever(_text("new", score=None))}
    other, hit = make_search_agent(
        sources,
        evaluator=_keep_all(5),
        memory=memory,
        pool_cap=lambda hits, limit: list(hits)[:limit],
    )("q")
    assert (hit.text, hit.score) == ("new", 0.9)


@pytest.mark.parametrize("nothing", [None, ""])
def test_a_copy_without_a_text_renews_no_date(nothing):
    store = _store("q", "a", at=1.0, now=100.0)
    found = replace(_hit("a"), text=nothing)
    make_search_agent({"s": _retriever(found)}, evaluator=_keep_all(2), memory=store)("q")
    assert _dates(store, "q") == {"a": 1.0}


def test_without_a_text_on_either_side_a_find_renews_the_date():
    store = PurposeStore(clock=lambda: 100.0)
    bare = replace(_hit("a"), text=None)
    store.write("q", [ExtractionUnit("q", bare.to_dict(), 1.0)])
    make_search_agent({"s": _retriever(bare)}, evaluator=_keep_all(2), memory=store)("q")
    assert _dates(store, "q") == {"a": 100.0}


# ----- a new text that is refused, and another part of the artifact ----------- #


def _part(index, text, score=0.9):
    return replace(_text(text, score=score), surface_index=index)


def _refusing(*texts):
    """Refuses ``texts``, and is satisfied from the second round of the first run on."""
    rounds = []

    def evaluator(task, pool):
        rounds.append([h.text for h in pool])
        relevant = [h for h in pool if h.text not in texts]
        return Judgement(relevant=relevant, sufficient=len(rounds) > 1)

    evaluator.rounds = rounds
    return evaluator


def _swept(store, *found, evaluator, **kwargs):
    agent = make_search_agent(
        {"s": _retriever(*found)}, evaluator=evaluator, memory=store, **kwargs
    )
    return [h.text for h in agent("q")]


def test_the_next_run_judges_today_s_text_also_when_this_one_refused_it():
    store, log = _remembering("q", _text("OLD answer"), _hit("b")), []
    evaluator = _refusing("NEW")
    found = _swept(store, _text("NEW"), evaluator=evaluator, run_log=log.append)
    assert found == ["text b"]
    assert _texts(store, "q") == {"a": "NEW", "b": "text b"}
    assert _dates(store, "q") == {"a": 1.0, "b": 1.0}  # a refused text renews no date
    ((old, new),) = log[1].replaced
    assert (old.text, new.text) == ("OLD answer", "NEW")
    assert json.loads(json.dumps(log[1].to_dict()))["replaced"][0][1]["text"] == "NEW"
    assert _swept(store, evaluator=evaluator) == ["text b"]  # not the old answer


def test_a_changed_part_is_changed_in_every_purpose_that_holds_it():
    store = _remembering("q", _part(3, "OLD"))
    old, other = _part(3, "OLD").to_dict(), _part(3, "another").to_dict()
    store.write("dogs", [ExtractionUnit("dogs", old, 2.0, importance=3.0, confidence=0.9)])
    store.write("birds", [ExtractionUnit("birds", other, 3.0, confidence=0.9)])
    store["odd"] = [ExtractionUnit("odd", {"artifact_id": "a", "source": "s"}, 4.0)]
    odd = store.backend[list(store.backend)[-1]]
    _swept(store, _part(3, "NEW"), evaluator=_refusing("NEW"))
    assert [_texts(store, p)["a"] for p in ("q", "dogs", "birds")] == ["NEW", "NEW", "another"]
    assert [_dates(store, p)["a"] for p in ("q", "dogs", "birds")] == [1.0, 2.0, 3.0]
    (dogs,), (birds,) = store["dogs"], store["birds"]
    assert (dogs.importance, dogs.confidence, birds.confidence) == (3.0, None, 0.9)
    assert store.backend[list(store.backend)[-1]] == odd


@pytest.mark.parametrize("why", ["refused", "cut"])
def test_an_old_text_that_the_recall_round_did_not_keep_is_changed_too(why):
    from raglab import Budget

    store = _remembering("q", _hit("b", 0.95), _text("OLD", score=0.5))
    size = 1 if why == "cut" else 9
    _swept(
        store,
        _text("NEW"),
        evaluator=_refusing("NEW", *(["OLD"] if why == "refused" else [])),
        budget=Budget(max_results_per_task=size),
    )
    assert _texts(store, "q")["a"] == "NEW"


def test_another_part_that_is_refused_changes_nothing_in_the_store():
    store, log = _remembering("q", _part(3, "part 3")), []
    found = _swept(
        store, _part(5, "part 5"), evaluator=_refusing("part 5"), run_log=log.append
    )
    assert found == [] and log[-1].replaced == ()
    assert _texts(store, "q") == {"a": "part 3"} and _dates(store, "q") == {"a": 1.0}


def test_a_changed_part_is_replaced_by_itself_and_not_by_a_better_one():
    store = _remembering("q", _part(3, "part 3"))
    found = [_part(3, "part 3, changed", score=0.5), _part(7, "part 7", score=0.9)]
    _swept(store, *found, evaluator=_refusing("part 7"))
    assert _texts(store, "q") == {"a": "part 3, changed"}


def test_a_part_that_moved_has_not_changed():
    store, log = _remembering("q", _part(3, "the part")), []
    found = [_part(4, "the part", score=0.4), _part(3, "put before it")]
    kept = _swept(store, *found, evaluator=_refusing(), run_log=log.append)
    assert kept == ["the part"]
    assert _texts(store, "q") == {"a": "the part"} and _dates(store, "q") == {"a": 100.0}
    assert log[-1].replaced == ()


@pytest.mark.parametrize("before, after", [(None, 3), (3, None), (None, None)])
def test_a_part_that_is_not_known_counts_as_the_same(before, after):
    store = _remembering("q", _part(before, "OLD"))
    _swept(store, _part(after, "NEW", score=None), evaluator=_refusing("NEW"))
    (unit,) = store["q"]
    assert (unit.hit["text"], unit.hit["score"]) == ("NEW", 0.9)


def test_what_takes_the_place_is_plain_json_and_the_embedding_stays():
    store = PurposeStore(clock=lambda: 100.0, embedder=lambda text: [1.0, 0.0])
    store.write("q", [ExtractionUnit("q", _text("OLD").to_dict(), 1.0)])
    new = replace(_text("NEW"), metadata={"n": np.int64(3)})
    _swept(store, new, evaluator=_refusing("NEW"))
    (record,) = store.backend.values()
    assert json.loads(json.dumps(record)) == record
    assert record["embedding"] == [1.0, 0.0]
    assert record["units"][0]["hit"]["metadata"] == {"n": 3}


@pytest.mark.parametrize("before, after", [(None, None), (3, None), (None, 3)])
def test_a_part_that_is_not_known_changes_no_other_purpose(before, after):
    """A retriever may give the line that matches the query: another text, no change."""
    store = _remembering("q", _part(before, "cats purr"))
    old = _part(before, "cats purr").to_dict()
    store.write("dogs", [ExtractionUnit("dogs", old, 2.0)])
    _swept(store, _part(after, "a word"), evaluator=_refusing("a word"))
    assert [_texts(store, p)["a"] for p in ("q", "dogs")] == ["a word", "cats purr"]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
@pytest.mark.parametrize("index", [3, None])
def test_a_text_that_any_round_finds_has_not_changed(order, index):
    from raglab import Budget

    store, log = _remembering("q", _part(index, "OLD")), []
    store.write("dogs", [ExtractionUnit("dogs", _part(index, "OLD").to_dict(), 2.0)])
    copies = [_part(index, "OLD"), _part(index, "put before it")]
    found = iter([[copies[i]] for i in order])

    def evaluator(task, pool):
        again = SubTask(task.goal + " more", task.sources)
        return Judgement(relevant=[], sufficient=False, refinement=again)

    make_search_agent(
        {"s": lambda query, **kw: next(found)},
        evaluator=evaluator,
        memory=store,
        run_log=log.append,
        budget=Budget(max_rounds=2),
    )("q")
    assert [_texts(store, p)["a"] for p in ("q", "dogs")] == ["OLD", "OLD"]
    assert [r.replaced for r in log] == [(), (), ()]


def test_what_an_early_round_found_changed_is_in_the_last_record():
    from raglab import Budget

    store, log = _remembering("q", _part(3, "OLD")), []
    found = iter([[_part(3, "NEW", 0.4), _part(3, "NEW, better", 0.8)], [_hit("b")]])

    def evaluator(task, pool):
        again = SubTask(task.goal + " more", task.sources)
        return Judgement(relevant=[], sufficient=False, refinement=again)

    make_search_agent(
        {"s": lambda query, **kw: next(found)},
        evaluator=evaluator,
        memory=store,
        run_log=log.append,
        budget=Budget(max_rounds=2),
    )("q")
    assert [len(r.replaced) for r in log] == [0, 0, 1]
    assert _texts(store, "q") == {"a": "NEW, better"}


def test_a_changed_part_does_not_change_its_twins():
    """The same text in another part, or in another source, is another unit."""
    store = _remembering("q", _part(3, "OLD"))
    twins = {"part": _part(5, "OLD"), "source": replace(_part(3, "OLD"), source="t")}
    for purpose, twin in twins.items():
        store.write(purpose, [ExtractionUnit(purpose, twin.to_dict(), 2.0)])
    _swept(store, _part(3, "NEW"), evaluator=_refusing("NEW"))
    assert [_texts(store, p)["a"] for p in ("q", *twins)] == ["NEW", "OLD", "OLD"]


def test_a_text_found_in_another_source_is_no_change():
    store = _remembering("q", _part(3, "OLD"))
    found = replace(_part(3, "NEW"), source="t")
    _swept(store, found, evaluator=_refusing("NEW"))
    assert _texts(store, "q") == {"a": "OLD"}


@pytest.mark.parametrize("blank", ["", None])
def test_a_unit_without_a_text_is_not_filled_with_a_refused_one(blank):
    store = _remembering("q", _part(3, blank))
    _swept(store, _part(3, "NEW"), evaluator=_refusing("NEW"))
    assert _texts(store, "q") == {"a": blank}


def test_a_record_that_does_not_read_costs_no_answer(caplog):
    store = _remembering("q", _part(3, "OLD"), _hit("b"))
    store.backend["broken"] = {"purpose": "broken", "embedding": None}
    assert _swept(store, _part(3, "NEW"), evaluator=_refusing("NEW")) == ["text b"]
    del store.backend["broken"]
    assert _texts(store, "q")["a"] == "NEW" and "broken" in caplog.text


def test_a_refused_hit_that_is_no_json_costs_no_answer():
    store = _remembering("q", _part(3, "OLD"), _hit("b"))
    new = replace(_part(3, "NEW"), metadata=None)
    assert _swept(store, new, evaluator=_refusing("NEW")) == ["text b"]
    assert _texts(store, "q")["a"] == "OLD"


@pytest.mark.parametrize("sufficient, refined", [(False, False), (True, True), (False, True)])
def test_the_store_is_corrected_however_the_run_ends(sufficient, refined):
    from raglab import Budget

    store = _remembering("q", _part(3, "OLD"))

    def evaluator(task, pool):
        again = SubTask("more", task.sources) if refined else None
        done = sufficient and "OLD" not in [h.text for h in pool]
        return Judgement(relevant=[], sufficient=done, refinement=again)

    _swept(store, _part(3, "NEW"), evaluator=evaluator, budget=Budget(max_rounds=2))
    assert _texts(store, "q") == {"a": "NEW"}


def test_a_changed_part_beside_one_that_is_not_known_changes_only_itself_elsewhere():
    known, unknown = _part(3, "OLD"), replace(_part(None, "line"), artifact_id="b")
    store = _remembering("q", known, unknown)
    store.write("dogs", [ExtractionUnit("dogs", h.to_dict(), 2.0) for h in (known, unknown)])
    today = [_part(3, "NEW"), replace(_part(None, "another line"), artifact_id="b")]
    _swept(store, *today, evaluator=_refusing("NEW", "another line"))
    assert _texts(store, "q") == {"a": "NEW", "b": "another line"}
    assert _texts(store, "dogs") == {"a": "NEW", "b": "line"}


def test_a_backend_that_cannot_be_listed_costs_no_answer(caplog):
    class NoList(dict):
        def __iter__(self):
            raise PermissionError("no listing")

    store = _remembering("q", _part(3, "OLD"), _hit("b"))
    store.backend = NoList(store.backend)
    assert _swept(store, _part(3, "NEW"), evaluator=_refusing("NEW")) == ["text b"]
    assert _texts(store, "q")["a"] == "NEW" and "no listing" in caplog.text


def test_a_run_log_can_write_a_refused_hit_as_json():
    import json

    lines = []
    store = _remembering("q", _part(3, "OLD"))
    new = replace(_part(np.int64(3), "NEW"), metadata=None)
    _swept(
        store,
        new,
        evaluator=_refusing("NEW"),
        run_log=lambda record: lines.append(json.dumps(record.to_dict())),
    )
    (pair,) = json.loads(lines[-1])["replaced"]
    same = {"source": "s", "artifact_id": "a", "surface_index": 3}
    assert pair == [{**same, "text": "OLD"}, {**same, "text": "NEW"}]


def test_a_later_sub_task_recalls_the_corrected_text():
    from raglab import Budget

    store, seen = _remembering("q", _part(3, "OLD")), []

    def evaluator(task, pool):
        seen.append([h.text for h in pool])
        return Judgement(relevant=[], sufficient=False)

    make_search_agent(
        {"s": lambda query, **kw: [_part(3, "NEW")]},
        planner=lambda query, sources: [SubTask("q", ("s",)), SubTask("q", ("s",))],
        evaluator=evaluator,
        memory=store,
        budget=Budget(max_rounds=1),
    )("q")
    assert seen == [["OLD"], ["NEW"], ["NEW"], ["NEW"]]


# ----- a label follows the body, and a failed judge is not the end ------------- #


def test_a_changed_body_is_judged_again_and_an_unchanged_one_is_not():
    judged, body = [], {"text": "OLD: nothing here"}
    evaluator = make_graded_rubric_evaluator(
        judge=_content_judge(judged),
        relevant_level="none",
        disclose_kwargs={"loader": lambda metadata: body["text"]},
    )
    levels = []
    for text in ("OLD: nothing here", "NEW answer: here", "NEW answer: here"):
        body["text"] = text
        judgement = evaluator(SubTask("q", ("s",)), [_text("the same snippet")])
        levels.append(judgement.graded["a"].level)
    assert levels == ["none", "core", "core"]
    assert judged == ["OLD: nothing here", "NEW answer: here"]


def test_a_change_that_the_judge_is_not_shown_costs_no_call():
    judged, bodies = [], iter(["answer: here, and more", "answer: here, and else"])
    evaluator = make_graded_rubric_evaluator(
        judge=_content_judge(judged),
        max_content_chars=len("answer: here"),
        disclose_kwargs={"loader": lambda metadata: next(bodies)},
    )
    for _ in range(2):
        assert evaluator(SubTask("q", ("s",)), [_text("a snippet")]).sufficient
    assert judged == ["answer: here"]


@pytest.mark.parametrize("error", [None, OSError("no such store")])
def test_a_body_that_no_longer_loads_keeps_its_label(error):
    judged, loads = [], iter(["answer: here"])

    def loader(metadata):
        body = next(loads, None)
        if body is None and error is not None:
            raise error
        return body

    evaluator = make_graded_rubric_evaluator(
        judge=_content_judge(judged), disclose_kwargs={"loader": loader}
    )
    for _ in range(3):
        judgement = evaluator(SubTask("q", ("s",)), [_text("a snippet")])
        assert [h.artifact_id for h in judgement.relevant] == ["a"]
    assert judged == ["answer: here"]


def test_a_changed_body_whose_judge_fails_has_no_label():
    """The label of the old body says nothing on the new one."""
    bodies = iter(["answer: here", "NEW"])

    def judge(*, content, **kw):
        if "NEW" in content:
            raise OSError("limit reached")
        return _content_judge([])(content=content)

    evaluator = make_graded_rubric_evaluator(
        judge=judge, disclose_kwargs={"loader": lambda metadata: next(bodies)}
    )
    task = SubTask("q", ("s",))
    assert evaluator(task, [_text("a snippet")]).sufficient
    with pytest.raises(OSError):
        evaluator(task, [_text("a snippet")])


def test_a_failed_judge_call_in_the_recall_round_is_followed_by_a_search():
    def judge(*, artifact_id, content, **kw):
        if artifact_id == "b":
            raise OSError("limit reached")
        return _content_judge([])(content=content)

    log = []
    retriever = _retriever(_text("answer: found today", "c"))
    agent = make_search_agent(
        {"s": retriever},
        evaluator=make_graded_rubric_evaluator(judge=judge),
        memory=_remembering("q", _text("answer: a"), _text("answer: b", "b")),
        run_log=log.append,
    )
    assert {h.artifact_id for h in agent("q")} == {"a", "c"}
    assert [(r.round, r.sufficient) for r in log] == [(-1, False), (0, True)]


def test_a_reply_that_does_not_parse_leaves_the_round_sufficient():
    """It would not parse the next time either: no search for that at every run."""

    def judge(*, artifact_id, content, **kw):
        return "no" if artifact_id == "b" else _content_judge([])(content=content)

    evaluator = make_graded_rubric_evaluator(judge=judge)
    hits = [_text("answer: a"), _text("answer: b", "b")]
    judged = evaluator(SubTask("q", ("s",)), hits)
    assert judged.sufficient and set(judged.graded) == {"a"}


class _Bodies:
    """A loader whose bodies change; an exception as a body is raised."""

    def __init__(self, **bodies):
        self.bodies = bodies

    def __call__(self, metadata):
        body = self.bodies[metadata["id"]]
        if isinstance(body, Exception):
            raise body
        return body


def _with_id(aid, text="a snippet", source="s"):
    return SearchHit(aid, "k", 0.9, text, {"id": aid}, source)


def _levels(evaluator, *hits, goal="q"):
    graded = evaluator(SubTask(goal, ("s",)), list(hits)).graded
    return {aid: label.level for aid, label in graded.items()}


def _grader(bodies, judged):
    return make_graded_rubric_evaluator(
        judge=_content_judge(judged),
        relevant_level="none",
        disclose_kwargs={"loader": bodies},
    )


def test_a_loader_that_fails_on_one_hit_is_no_matter_for_the_others():
    judged, bodies = [], _Bodies(a="answer: a", b="nothing")
    evaluator = _grader(bodies, judged)
    a, b, c = map(_with_id, "abc")
    assert _levels(evaluator, a, b) == {"a": "core", "b": "none"}
    bodies.bodies = {"a": OSError("gone"), "b": "answer: now", "c": "answer: c"}
    assert _levels(evaluator, a, b, c) == dict.fromkeys("abc", "core")
    assert judged == ["answer: a", "nothing", "answer: now", "answer: c"]


def test_a_loader_that_fails_on_a_hit_without_a_label_raises():
    evaluator = _grader(_Bodies(a="answer: a", b=OSError("gone")), [])
    assert _levels(evaluator, _with_id("a")) == {"a": "core"}
    with pytest.raises(OSError):
        _levels(evaluator, _with_id("a"), _with_id("b"))


def test_a_label_given_on_a_snippet_holds_when_the_loader_fails_later():
    judged, bodies = [], _Bodies(a=None)
    evaluator = _grader(bodies, judged)
    assert _levels(evaluator, _with_id("a", "answer: here")) == {"a": "core"}
    bodies.bodies["a"] = OSError("gone")
    assert _levels(evaluator, _with_id("a", "answer: here")) == {"a": "core"}
    assert judged == ["answer: here"]


def test_the_last_body_that_was_read_decides_when_none_loads():
    judged, bodies = [], _Bodies(a="answer: here")
    evaluator = _grader(bodies, judged)
    levels = []
    for body in ("answer: here", "nothing", "answer: here", None):
        bodies.bodies["a"] = body
        levels.append(_levels(evaluator, _with_id("a"))["a"])
    assert levels == ["core", "none", "core", "core"] and len(judged) == 2


@pytest.mark.parametrize("change", ["emptied", "judge failed"])
def test_a_label_does_not_come_back_after_its_body_changed(change):
    judged, bodies = [], _Bodies(a="answer: here")
    grade = _content_judge(judged)

    def judge(*, content, **kw):
        if content == "NEW":
            raise OSError("limit reached")
        return grade(content=content)

    evaluator = make_graded_rubric_evaluator(
        judge=judge, relevant_level="none", disclose_kwargs={"loader": bodies}
    )
    assert _levels(evaluator, _with_id("a")) == {"a": "core"}
    if change == "emptied":
        bodies.bodies["a"] = ""
    else:
        bodies.bodies["a"] = "NEW"
        with pytest.raises(OSError):
            _levels(evaluator, _with_id("a"))
        bodies.bodies["a"] = None
    assert _levels(evaluator, _with_id("a")) == {"a": "none"}  # that of the snippet
    assert judged == ["answer: here", "a snippet"]


def test_a_label_is_for_one_goal_and_one_source():
    judged = []
    evaluator = _grader(_Bodies(a="answer: here"), judged)
    task = SubTask("q", ("s", "t"))
    evaluator(task, [_with_id("a"), _with_id("a", source="t")])
    _levels(evaluator, _with_id("a"), goal="another goal")
    _levels(evaluator, _with_id("a"))
    assert judged == ["answer: here"] * 3


def test_a_body_that_is_not_valid_unicode_is_judged():
    judged = []
    assert _levels(_grader(_Bodies(a="answer: \ud800"), judged), _with_id("a"))


def test_a_sufficient_round_is_the_last_one_also_with_a_refinement():
    log = []

    def evaluator(task, pool):
        return Judgement(relevant=pool, sufficient=True, refinement=SubTask("more", ("s",)))

    make_search_agent(
        {"s": lambda query, **kw: [_hit("b")]}, evaluator=evaluator, run_log=log.append
    )("q")
    assert [r.round for r in log] == [0]
