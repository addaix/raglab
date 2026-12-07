# raglab.citing

Citer / Verifier as pure code: confirm that each result supports its use.

A [`Citer`](raglab.agent.html.md#raglab.agent.Citer) receives the final ranked results and returns them.
Verification needs a *claim* (what the result is being used for); the agent has no
generated text, so the claim comes from an injected `claim_of` (by default the
`evidence_quote` a graded evaluator recorded, see [`raglab.judging`](raglab.judging.html.md#module-raglab.judging)). The
judgement itself is an injected [`Verifier`](#raglab.citing.Verifier) `(claim, result) -> Verdict`.

Two deterministic verifiers ship, needing no model and no dependency:

- [`quote_verifier()`](#raglab.citing.quote_verifier): the claim is a quote; supported iff it occurs verbatim
  (whitespace and case insensitive) in the result’s text;
- [`make_overlap_verifier()`](#raglab.citing.make_overlap_verifier): supported iff enough of the claim’s words occur in
  one sentence of the text (a lexical check, strictly weaker than an NLI model,
  which can be injected at the same seam).

```pycon
>>> from ir import SearchHit
>>> hit = SearchHit("a", "k", 1.0, "Cats purr. Dogs bark loudly.", {})
>>> quote_verifier("dogs  BARK", hit).supported
True
>>> quote_verifier("fish swim", hit).supported
False
>>> citer = make_citer(claim_of=lambda r: "fish swim")
>>> citer([hit])
[]
```

### Module Attributes

| [`Verifier`](#raglab.citing.Verifier)   | the open-closed seam (a model-backed NLI check plugs in here).   |
|-------------------------------------------------------------|------------------------------------------------------------------|

### Functions

| [`quote_verifier`](#raglab.citing.quote_verifier)(claim, result, \*[, min_chars])   | Supported iff *claim* occurs verbatim in the result's text (normalised).                                             |
|---------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------|
| [`make_overlap_verifier`](#raglab.citing.make_overlap_verifier)(\*[, min_overlap, ...])    | A verifier: supported iff a sentence holds `min_overlap` of the claim's words.                                       |
| [`evidence_claim_of`](#raglab.citing.evidence_claim_of)(result)                        | Default claim: the result's `metadata['evidence_quote']`, if it has one.                                             |
| [`cite_claims`](#raglab.citing.cite_claims)(claims, results, \*[, verifier])     | Check every claim against every result (for the generation layer's use).                                             |
| [`make_citer`](#raglab.citing.make_citer)([verifier, claim_of, ...])            | Build a [`Citer`](raglab.agent.html.md#raglab.agent.Citer) that verifies each result's claim. |

### Classes

| [`Verdict`](#raglab.citing.Verdict)(supported[, evidence_quote, reason])   | A verifier's answer: supported or not, the span that shows it, and why not.   |
|-------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| [`Citation`](#raglab.citing.Citation)(claim, artifact_id, verdict)          | One claim checked against one result.                                         |

### *class* raglab.citing.Citation(claim, artifact_id, verdict)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One claim checked against one result.

### *class* raglab.citing.Verdict(supported, evidence_quote='', reason='')

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A verifier’s answer: supported or not, the span that shows it, and why not.

### raglab.citing.Verifier

the open-closed seam (a model-backed NLI check
plugs in here).

* **Type:**
  `(claim, result) -> Verdict`

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `SearchHit`], [`Verdict`](#raglab.citing.Verdict)]

### raglab.citing.cite_claims(claims, results, \*, verifier=<function quote_verifier>)

Check every claim against every result (for the generation layer’s use).

A verifier that raises is recorded as unsupported with the error as reason,
never guessed.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`Citation`](#raglab.citing.Citation)]

### raglab.citing.evidence_claim_of(result)

Default claim: the result’s `metadata['evidence_quote']`, if it has one.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### raglab.citing.make_citer(verifier=<function quote_verifier>, \*, claim_of=<function evidence_claim_of>, unsupported='drop', require_claim=False)

Build a [`Citer`](raglab.agent.html.md#raglab.agent.Citer) that verifies each result’s claim.

Each result carries the verdict in `metadata['citation']`
(`{'supported', 'claim', 'evidence_quote', 'reason'}`). `unsupported`:
`'drop'` removes failing results, `'flag'` and `'keep'` leave them in
order (`'keep'` without annotating them). A result with no claim has nothing
to verify: kept as is, or dropped when `require_claim`. Order is preserved.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[`SearchHit`]], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[`SearchHit`]]

### raglab.citing.make_overlap_verifier(, min_overlap=0.6, min_words=2)

A verifier: supported iff a sentence holds `min_overlap` of the claim’s words.

The best-matching sentence is the `evidence_quote`. Word sets are compared
case-insensitively; a claim with fewer than `min_words` words is refused.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `SearchHit`], [`Verdict`](#raglab.citing.Verdict)]

### raglab.citing.quote_verifier(claim, result, , min_chars=3)

Supported iff *claim* occurs verbatim in the result’s text (normalised).

* **Return type:**
  [`Verdict`](#raglab.citing.Verdict)
