"""The graded evaluator's quote reaches the citer, which looks for it where it came from."""

import pytest
from ir import SearchHit

from raglab import (
    Budget,
    SubTask,
    make_citer,
    make_graded_rubric_evaluator,
    make_overlap_verifier,
    make_search_agent,
)

TASK = SubTask(goal="graph library", sources=("pkgs",))
BODY = {
    "graphy.md": "Graphy.\n\nNodes, edges and\n  Traversals of large graphs, in one package.",
    "charts.md": "Charts of every kind, drawn from a table.",
}
STORE = {"disclose_kwargs": {"store": BODY}}


def _hit(name, text="A snippet.", **metadata):
    return SearchHit(name, "k", 1.0, text, {"path": f"{name}.md", **metadata}, "pkgs")


HITS = [_hit("graphy"), _hit("charts")]


def _judge(**quotes):
    def judge(*, artifact_id, **kw):
        flags = dict.fromkeys(("is_about", "is_supported", "is_useful"), True)
        return {"level": "core", **flags, "evidence_quote": quotes.get(artifact_id, "")}

    return judge


def _agent(judge, citer, **kwargs):
    evaluator = make_graded_rubric_evaluator(
        judge=judge, require_evidence_quote=False, **STORE, **kwargs
    )
    return make_search_agent(
        {"pkgs": lambda query, **kw: HITS}, evaluator=evaluator, citer=citer
    )


def _citations(results):
    return {r.artifact_id: r.metadata.get("citation") for r in results}


def test_a_quote_from_the_full_text_is_checked_and_found():
    judge = _judge(graphy="edges AND traversals of large graphs")
    found = _citations(_agent(judge, make_citer())("q"))
    assert found["graphy"]["supported"] is True
    assert found["charts"] is None  # the judge gave no quote: nothing to check


def test_a_quote_that_is_nowhere_in_the_text_is_flagged_not_dropped():
    judge = _judge(graphy="edges and traversals", charts="a drawing of a cat")
    found = _citations(_agent(judge, make_citer())("q"))
    assert found["graphy"]["supported"] is True
    assert found["charts"]["supported"] is False
    assert found["charts"]["claim"] == "a drawing of a cat"
    assert "not found" in found["charts"]["reason"]


def test_an_explicit_policy_holds_for_recorded_quotes_too():
    judge = _judge(graphy="edges and traversals", charts="a drawing of a cat")
    dropped = _agent(judge, make_citer(unsupported="drop"))("q")
    assert set(_citations(dropped)) == {"graphy"}
    kept = _agent(judge, make_citer(unsupported="keep"))("q")
    assert _citations(kept)["charts"] is None


def test_the_overlap_verifier_reads_the_recorded_text_too():
    judge = _judge(graphy="Traversals of large graphs")
    found = _citations(_agent(judge, make_citer(make_overlap_verifier()))("q"))
    assert found["graphy"]["supported"] is True


@pytest.mark.parametrize(
    "copied", ["nodes edges and traversals of large graphs", "Graphy. Nodes, edges"]
)
def test_the_overlap_verifier_reads_a_recorded_span_as_one_unit(copied):
    quote = copied.replace("nodes edges", "Nodes, edges")
    found = _citations(
        _agent(_judge(graphy=quote), make_citer(make_overlap_verifier(min_overlap=0.9)))("q")
    )
    assert found["graphy"]["supported"] is True


def test_a_claim_across_the_sentences_of_a_recorded_span_is_not_supported():
    text = "Aspirin relieves pain. Ibuprofen causes ulcers. Paracetamol harms the liver."
    hit = _hit("a", text, evidence_quote=text, evidence_text=text)
    verifier = make_overlap_verifier(min_overlap=0.8)
    assert verifier(text, hit).supported
    mixed = "Aspirin causes ulcers and harms the liver"
    assert not verifier(mixed, hit).supported
    replaced = _hit("a", text, evidence_quote=mixed, evidence_text=text)
    assert not verifier(mixed, replaced).supported
    assert make_citer(verifier)([replaced]) == []


def test_a_recorded_quote_in_another_case_is_flagged_when_the_verifier_refuses_it():
    hit = _hit("a", evidence_quote="Graph", evidence_text="graph")
    (kept,) = make_citer(make_overlap_verifier())([hit])  # one word is too few for it
    assert kept.metadata["citation"]["supported"] is False


def test_a_quote_put_in_the_place_of_a_recorded_one_is_dropped_when_it_fails():
    hit = _hit("a", evidence_quote="my own claim", evidence_text="Nodes, edges")
    assert make_citer()([hit]) == []


def test_another_claim_on_a_judged_result_is_dropped_when_it_fails():
    judge = _judge(graphy="edges and traversals")
    citer = make_citer(claim_of=lambda result: "a claim of my own")
    assert _agent(judge, citer)("q") == []


def test_the_recorded_text_is_the_span_of_the_content():
    judge = _judge(graphy="nodes, edges and traversals", charts="a cat")
    evaluator = make_graded_rubric_evaluator(
        judge=judge, require_evidence_quote=False, **STORE
    )
    judged = evaluator(TASK, HITS)
    recorded = {h.artifact_id: h.metadata["evidence_text"] for h in judged.relevant}
    assert recorded == {"graphy": "Nodes, edges and\n  Traversals", "charts": ""}
    assert "evidence_quote" not in HITS[0].metadata  # the hits themselves are untouched
    again = evaluator(TASK, judged.relevant)  # a later round: no judge call, same record
    assert again.relevant == judged.relevant


def test_an_evaluation_replaces_what_an_earlier_one_recorded():
    first = make_graded_rubric_evaluator(judge=_judge(graphy="edges and traversals"), **STORE)
    second = make_graded_rubric_evaluator(judge=_judge(), require_evidence_quote=False, **STORE)
    (kept,) = first(TASK, HITS[:1]).relevant
    (kept,) = second(TASK, [kept]).relevant
    assert kept == HITS[0]


@pytest.mark.parametrize("quotes", [{}, {"graphy": "edges and traversals"}])
def test_a_quote_that_the_caller_put_on_a_hit_stays(quotes):
    mine = _hit("graphy", evidence_quote="my own claim")
    evaluator = make_graded_rubric_evaluator(
        judge=_judge(**quotes), require_evidence_quote=False, **STORE
    )
    kept = evaluator(TASK, [mine]).relevant
    assert kept == [mine]
    assert make_citer()(kept) == []  # it is the caller's claim that is checked


def test_the_gate_measures_a_quote_without_its_case():
    from raglab import GradedLabel, apply_gates

    label = GradedLabel("core", True, True, True, "Straße1")  # 8 characters as "strasse1"
    assert apply_gates(label, "Die Straße1.", min_quote_chars=8).level == "core"
    label = GradedLabel("core", True, True, True, "")
    assert apply_gates(label, "abc", min_quote_chars=0).level == "core"


@pytest.mark.parametrize(
    "quote, content, span",
    [
        ("STRASSE frei", "Die Straße  frei.", "Straße  frei"),
        ("  frei ", "Die Straße\nfrei", "frei"),
        ("x\ty", "a  x \n y  b", "x \n y"),
        ("", "abc", ""),
        ("abcd", "abc", ""),
    ],
)
def test_find_quote(quote, content, span):
    from raglab.judging import _find_quote

    assert _find_quote(quote, content) == span


# -- label_corpus judges what it retrieves -------------------------------------


def _many(query, **kw):
    first = {"q1": 0, "q2": 40, "q3": 80}[query]
    return [SearchHit(f"d{first + i:03}", "k", 1.0 - i / 100, "text", {}) for i in range(50)]


def _three_queries(task, source):
    from raglab.agent import LowLevelQuery

    return [LowLevelQuery(source, q) for q in ("q1", "q2", "q3")]


def _label(recwarn, **kwargs):
    from raglab.recipes import label_corpus

    judge = _judge()
    result = label_corpus(
        None, facets=["f"], retriever=_many, formulator=_three_queries, judge=judge,
        require_evidence_quote=False, **kwargs,
    )
    return result, [str(w.message) for w in recwarn if "not judged" in str(w.message)]


def test_label_corpus_judges_every_candidate_of_every_query(recwarn):
    result, warned = _label(recwarn)
    assert len(result.labels) == result.coverage["f"].judged == 130
    assert warned == []


def test_label_corpus_counts_what_a_budget_holds_back(recwarn):
    result, warned = _label(recwarn, budget=Budget(max_results_per_task=50))
    assert len(result.labels) == 50
    assert len(warned) == 1 and "f: 80" in warned[0]


def _label_two_rounds(recwarn, *rounds, limit):
    from raglab.recipes import label_corpus

    def retriever(query, **kw):
        ids = rounds[0] if query == "f" else rounds[1]
        return [SearchHit(i, "k", 1.0 - n / 10, "text", {}) for n, i in enumerate(ids)]

    def judge(**kw):
        return {"level": "none", "evidence_quote": ""}

    result = label_corpus(
        None, facets=["f"], retriever=retriever, judge=judge,
        reformulate=lambda goal, labels: "again",
        budget=Budget(max_results_per_task=limit, max_rounds=2),
    )
    warned = [str(w.message) for w in recwarn if "not judged" in str(w.message)]
    return set(result.labels), warned


def test_a_candidate_judged_in_any_round_is_not_counted(recwarn):
    later = _label_two_rounds(recwarn, ["a", "b"], ["b"], limit=1)
    assert later == ({"a", "b"}, [])
    earlier = _label_two_rounds(recwarn, ["a", "b"], ["c", "d", "a", "b"], limit=2)
    assert earlier == ({"a", "b", "c", "d"}, [])


def test_the_count_covers_every_round(recwarn):
    judged, warned = _label_two_rounds(recwarn, ["a", "b"], ["c", "d"], limit=1)
    assert judged == {"a", "c"}
    assert len(warned) == 1 and "f: 2" in warned[0]
