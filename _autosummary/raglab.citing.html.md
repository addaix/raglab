# raglab.citing

Citer / Verifier as pure code: confirm that each result supports its use.

A [`Citer`](raglab.agent.html.md#raglab.agent.Citer) receives the final ranked results and returns them.
Verification needs a *claim* (what the result is being used for); the agent has no
generated text, so the claim comes from an injected `claim_of` (by default the
`evidence_quote` a graded evaluator recorded, see [`raglab.judging`](raglab.judging.html.md#module-raglab.judging)). That quote
comes from the content the judge read, of which the result’s text may be a snippet: the
evaluator records the span it copies too (`evidence_text`), and both are read here. The
judgement itself is an injected [`Verifier`](#raglab.citing.Verifier) `(claim, result) -> Verdict`.

Two deterministic verifiers ship, needing no model and no dependency:

- [`quote_verifier()`](#raglab.citing.quote_verifier): the claim is a quote; supported iff it occurs verbatim
  (whitespace and case insensitive) in the result’s text, or in its `evidence_text`;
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

A *generated* answer is verified claim by claim ([`verify_answer()`](#raglab.citing.verify_answer)): a claim is
supported iff at least one of the results the generator was given supports it.

```pycon
>>> report = verify_answer("Cats purr. Fish swim.", [hit], verifier=make_overlap_verifier(min_words=1))
>>> [c.supported for c in report.checks], report.unsupported_rate
([True, False], 0.5)
```

### Module Attributes

| [`Verifier`](#raglab.citing.Verifier)   | the open-closed seam (a model-backed NLI check plugs in here).   |
|-------------------------------------------------------------|------------------------------------------------------------------|

### Functions

| [`quote_verifier`](#raglab.citing.quote_verifier)(claim, result, \*[, min_chars])   | Supported iff *claim* occurs verbatim (normalised) in the result's text or evidence.                                 |
|---------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------|
| [`make_overlap_verifier`](#raglab.citing.make_overlap_verifier)(\*[, min_overlap, ...])    | A verifier: supported iff a sentence holds `min_overlap` of the claim's words.                                       |
| [`evidence_claim_of`](#raglab.citing.evidence_claim_of)(result)                        | Default claim: the result's `metadata['evidence_quote']`, if it has one.                                             |
| [`cite_claims`](#raglab.citing.cite_claims)(claims, results, \*[, verifier])     | Check every claim against every result (for the generation layer's use).                                             |
| [`make_citer`](#raglab.citing.make_citer)([verifier, claim_of, ...])            | Build a [`Citer`](raglab.agent.html.md#raglab.agent.Citer) that verifies each result's claim. |
| [`split_sentences`](#raglab.citing.split_sentences)(text)                            | The default claim splitter: sentences (and lines) of the answer, empties dropped.                                    |
| [`verify_answer`](#raglab.citing.verify_answer)(answer, results, \*[, ...])        | Verify a generated answer against the results the generator was given.                                               |

### Classes

| [`Verdict`](#raglab.citing.Verdict)(supported[, evidence_quote, reason])   | A verifier's answer: supported or not, the span that shows it, and why not.   |
|-------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| [`Citation`](#raglab.citing.Citation)(claim, artifact_id, verdict)          | One claim checked against one result.                                         |
| [`ClaimCheck`](#raglab.citing.ClaimCheck)(claim[, citations, min_supporting]) | One generated claim, with the verdict of every result it was checked against. |
| [`AnswerReport`](#raglab.citing.AnswerReport)(checks)                           | Every claim of a generated answer, checked against the results it was given.  |

### *class* raglab.citing.AnswerReport(checks)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Every claim of a generated answer, checked against the results it was given.

#### *property* unsupported_rate *: [float](https://docs.python.org/3/builtins/functions.html#float) | [None](https://docs.python.org/3/builtins/constants.html#None)*

Share of claims no result supports; `None` for an answer with no claim.

### *class* raglab.citing.Citation(claim, artifact_id, verdict)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One claim checked against one result.

### *class* raglab.citing.ClaimCheck(claim, citations=(), min_supporting=1)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One generated claim, with the verdict of every result it was checked against.

`supporting` lists the supporting artifacts only when there are enough of them
(`min_supporting`); `reasons` says why it is unsupported otherwise.

#### *property* evidence_quote *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

The first supporting result’s quote (’’ when unsupported).

#### *property* reasons *: [tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), ...]*

Why the claim is unsupported (empty when supported).

#### *property* supporting *: [tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), ...]*

Distinct supporting artifact ids, in result order; empty unless enough support.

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

### raglab.citing.make_citer(verifier=<function quote_verifier>, \*, claim_of=<function evidence_claim_of>, unsupported=None, require_claim=False)

Build a [`Citer`](raglab.agent.html.md#raglab.agent.Citer) that verifies each result’s claim.

Each result carries the verdict in `metadata['citation']`
(`{'supported', 'claim', 'evidence_quote', 'reason'}`). `unsupported`:
`'drop'` removes failing results, `'flag'` and `'keep'` leave them in
order (`'keep'` without annotating them). By default failing results are dropped,
except where the claim is a quote that a graded evaluator recorded: that evaluator
kept the result knowing whether it found the quote, so the result is flagged (a
quote put in the place of one that was not found is flagged too).
A result carries one claim, also when several sub-tasks found it. A
result with no claim has nothing to verify: kept as is, or dropped when
`require_claim`. Order is preserved.

```pycon
>>> from ir import SearchHit
>>> recorded = {"evidence_quote": "cats bark", "evidence_text": ""}
>>> hit = SearchHit("a", "k", 1.0, "Cats purr.", recorded)
>>> [r.metadata["citation"]["supported"] for r in make_citer()([hit])]
[False]
>>> make_citer(unsupported="drop")([hit])
[]
```

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[`SearchHit`]], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[`SearchHit`]]

### raglab.citing.make_overlap_verifier(`*`, min_overlap=0.6, min_words=2)

A verifier: supported iff a sentence holds `min_overlap` of the claim’s words.

The best-matching sentence is the `evidence_quote`. Word sets are compared
case-insensitively; a claim with fewer than `min_words` words is refused.

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `SearchHit`], [`Verdict`](#raglab.citing.Verdict)]

### raglab.citing.quote_verifier(claim, result, `*`, min_chars=3)

Supported iff *claim* occurs verbatim (normalised) in the result’s text or evidence.

* **Return type:**
  [`Verdict`](#raglab.citing.Verdict)

### raglab.citing.split_sentences(text)

The default claim splitter: sentences (and lines) of the answer, empties dropped.

```pycon
>>> split_sentences("One. Two!  Three")
['One.', 'Two!', 'Three']
```

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### raglab.citing.verify_answer(answer, results, \*, verifier=<function quote_verifier>, splitter=<function split_sentences>, min_supporting=1)

Verify a generated answer against the results the generator was given.

`answer` is text, cut into claims by `splitter` (an injected seam: an LLM claim
decomposer plugs in here; the default splits after every full stop, so “Dr.” ends
a claim), or the claims already; blank claims are dropped either way. A claim is
supported iff at least `min_supporting` *distinct* results (by artifact id) have a
supporting verdict; each [`ClaimCheck`](#raglab.citing.ClaimCheck) keeps every verdict. A verifier that
raises counts against the claim ([`cite_claims()`](#raglab.citing.cite_claims)); no results means every claim
is unsupported. Pure code: no model unless the injected verifier or splitter is one.
The verifier sees one result at a time, so a claim that needs two results together
is not verifiable here.

* **Return type:**
  [`AnswerReport`](#raglab.citing.AnswerReport)
