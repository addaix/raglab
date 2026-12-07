"""Tests for the pure-code Citer/Verifier (raglab#2): no model, no network."""

import pytest
from ir import SearchHit

from raglab import Citer, SingleContextAgent
from raglab.citing import (
    Verdict,
    cite_claims,
    evidence_claim_of,
    make_citer,
    make_overlap_verifier,
    quote_verifier,
)


def _hit(aid, text, **meta):
    return SearchHit(aid, "k", 1.0, text, dict(meta))


A = _hit(
    "a",
    "Cats purr softly.  Dogs bark   loudly at night.",
    evidence_quote="dogs BARK loudly",
)
B = _hit("b", "Birds sing.", evidence_quote="fish swim")
C = _hit("c", "No claim here.")


def test_quote_verifier_normalises_whitespace_and_case():
    assert quote_verifier("DOGS bark   loudly", A).supported
    assert not quote_verifier("fish swim", A).supported
    assert "shorter" in quote_verifier("a", A).reason


def test_overlap_verifier_picks_best_sentence():
    v = make_overlap_verifier(min_overlap=0.6)
    ok = v("dogs bark at night", A)
    assert ok.supported and ok.evidence_quote == "Dogs bark   loudly at night."
    no = v("fish swim deeply", A)
    assert not no.supported and "%" in no.reason
    assert not v("dogs", A).supported  # too few words


def test_default_citer_drops_unsupported_keeps_unclaimed():
    out = make_citer()([A, B, C])
    assert [r.artifact_id for r in out] == ["a", "c"]
    assert out[0].metadata["citation"]["supported"] is True
    assert "citation" not in out[1].metadata  # nothing to verify


def test_flag_keeps_order_and_annotates():
    out = make_citer(unsupported="flag")([A, B])
    assert [r.artifact_id for r in out] == ["a", "b"]
    assert out[1].metadata["citation"]["supported"] is False
    assert out[1].metadata["citation"]["reason"]


def test_keep_does_not_annotate_failures():
    out = make_citer(unsupported="keep")([B])
    assert out == [B]


def test_require_claim_drops_unclaimed():
    assert [r.artifact_id for r in make_citer(require_claim=True)([A, C])] == ["a"]


def test_input_not_mutated():
    make_citer()([A])
    assert "citation" not in A.metadata


def test_injected_verifier_and_claim_of_with_fakes():
    seen = []

    def fake(claim, result):
        seen.append((claim, result.artifact_id))
        return Verdict(result.artifact_id == "b", reason="fake")

    citer = make_citer(fake, claim_of=lambda r: f"claim-{r.artifact_id}")
    assert [r.artifact_id for r in citer([A, B])] == ["b"]
    assert seen == [("claim-a", "a"), ("claim-b", "b")]


def test_raising_verifier_fails_closed():
    def boom(claim, result):
        raise RuntimeError("down")

    assert make_citer(boom)([A]) == []
    kept = make_citer(boom, unsupported="flag")([A])
    assert "verifier error" in kept[0].metadata["citation"]["reason"]


def test_bad_policy_rejected():
    with pytest.raises(ValueError):
        make_citer(unsupported="nope")


def test_cite_claims_cross_product():
    cites = cite_claims(["dogs bark", "fish swim"], [A, B])
    assert [(c.claim, c.artifact_id, c.verdict.supported) for c in cites] == [
        ("dogs bark", "a", True),
        ("dogs bark", "b", False),
        ("fish swim", "a", False),
        ("fish swim", "b", False),
    ]


def test_evidence_claim_of_ignores_blank():
    assert evidence_claim_of(_hit("x", "t", evidence_quote="  ")) is None
    assert evidence_claim_of(C) is None


def test_citer_satisfies_protocol_and_runs_in_agent():
    citer = make_citer()
    assert isinstance(citer, Citer)
    agent = SingleContextAgent(sources={"s": lambda q, **kw: [A, B, C]}, citer=citer)
    assert {r.artifact_id for r in agent("q")} == {"a", "c"}


# --- a generated answer, verified claim by claim ----------------------------------------------------------------

from raglab.citing import split_sentences, verify_answer  # noqa: E402


def test_verify_answer_checks_each_sentence_against_every_result():
    report = verify_answer("Dogs bark loudly. Fish swim deeply.", [A, B], verifier=make_overlap_verifier(min_words=1))
    first, second = report.checks
    assert first.supported and first.supporting == ("a",) and first.evidence_quote.startswith("Dogs bark")
    assert not second.supported and second.supporting == () and len(second.reasons) == 2
    assert report.unsupported == (second,) and report.unsupported_rate == 0.5


def test_verify_answer_takes_claims_already_split_and_a_custom_splitter():
    assert verify_answer(["dogs bark loudly"], [A]).checks[0].supported
    report = verify_answer("dogs bark loudly; fish swim", [A], splitter=lambda t: t.split("; "))
    assert [c.supported for c in report.checks] == [True, False]


def test_min_supporting_needs_that_many_results_and_validates():
    twin = _hit("a2", "Dogs bark loudly at dawn.")
    assert verify_answer(["dogs bark loudly"], [A, twin], min_supporting=2).checks[0].supporting == ("a", "a2")
    short = verify_answer(["dogs bark loudly"], [A, B], min_supporting=2).checks[0]
    assert not short.supported and short.evidence_quote == ""
    assert short.reasons == ("1 of the 2 required results support it",)
    dup = [A, _hit("a", "Dogs bark loudly again.")]  # one artifact, two hits: still one result
    assert verify_answer(["dogs bark loudly"], dup, min_supporting=2).checks[0].supporting == ()
    with pytest.raises(ValueError):
        verify_answer(["x"], [A], min_supporting=0)


def test_no_results_or_no_claims_and_a_failing_verifier_fail_closed():
    assert verify_answer("Dogs bark.", []).unsupported_rate == 1.0
    assert verify_answer("", [A]).unsupported_rate is None

    def boom(claim, result):
        raise RuntimeError("down")

    check = verify_answer(["dogs bark"], [A], verifier=boom).checks[0]
    assert not check.supported and "verifier error" in check.reasons[0]


def test_split_sentences_drops_empties():
    assert split_sentences("One.  Two!\n\nThree") == ["One.", "Two!", "Three"]


def test_results_may_be_a_one_pass_iterable_and_blank_claims_are_dropped():
    report = verify_answer(["dogs bark", "cats purr", "  ", ""], (r for r in [A]))
    assert [c.supported for c in report.checks] == [True, True]
    assert [len(c.citations) for c in report.checks] == [1, 1]


def test_min_supporting_is_checked_before_the_splitter_runs():
    def splitter(text):
        raise AssertionError("an LLM splitter must not be paid for first")

    with pytest.raises(ValueError):
        verify_answer("x", [A], splitter=splitter, min_supporting=0)
