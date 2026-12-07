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
