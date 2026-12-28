# Changelog

All notable changes to this project are documented in this file.

The format is inspired by [Keep a Changelog](https://keepachangelog.com/);
each section corresponds to a git version tag (which is also the release
published to PyPI). Entries are commit subjects and PR titles, verbatim.

## [Unreleased]

- When today's text takes the place of a remembered one: it is there once, also for an artifact remembered in several parts; it gets the best remembered score when it has none; and a copy found without a text no longer renews the date of the remembered one
- A numpy score orders the hits of a source like any other number; it counted as no score
- `PurposeStore` puts today's text in the place of a remembered one that a sweep found changed, with the date as it is, also when the evaluator refuses today's text: the next run judges today's text, not the old one. It does so in every purpose that holds the old text when both hits have a `surface_index`, else in the purpose of the run. Another part of the artifact does not count as a changed text. `RoundRecord.replaced` has the pairs, in the record of the last round
- The graded evaluator judges a body that changed anew, also in a long-lived evaluator. For that it reads the body of each candidate in every round, not once; it makes no second judge call for content that it has judged
- A round in which a call of the graded evaluator's judge raised is not sufficient: a run with a memory then searches, where it answered from memory with a line in the log
- `label_corpus` warns about candidates that the judge failed on, with their number in `FacetCoverage.ungraded`
- `label_corpus` keeps the labels it has when the judge fails, or a document cannot be read, for a whole later round, and warns with the error; it raised. Without any label it raises as before. A caller that retries on the error looks for the warning; `FacetCoverage.ungraded` counts the candidates without a label

## [0.2.26] - 2026-12-28

- label_corpus keeps the labels it has when a later round or facet fails as a whole ([#40](https://github.com/addaix/raglab/pull/40))

## [0.2.25] - 2026-12-28

- The store corrects a remembered text that changed, also when today's is refused ([#36](https://github.com/addaix/raglab/pull/36))

## [0.2.24] - 2026-12-28

- A label follows the body it was given on; a failed judge call is counted, and not the end ([#37](https://github.com/addaix/raglab/pull/37))

## [0.2.23] - 2026-12-26

- Today's copy of a remembered artifact: once, with a score, and renewing the date only with a text ([#35](https://github.com/addaix/raglab/pull/35))

## [0.2.22] - 2026-12-26

- The graded evaluator records its judge's quote, when there is one, on the results it keeps (`metadata["evidence_quote"]`), with the span of the judged content it copies (`metadata["evidence_text"]`, empty when it is not in there), so `make_citer()` has something to check after it. A result whose recorded quote is not found is flagged, not dropped, unless `unsupported="drop"` is given
- `label_corpus` judges every candidate its queries retrieve; with a `budget`, it warns with the number of candidates that `max_results_per_task` held back
- The citer checks the graded evaluator's quotes; label_corpus judges all it retrieves ([#34](https://github.com/addaix/raglab/pull/34))

## [0.2.21] - 2026-12-26

- A failing judge keeps the hits that have a label; the llm extra covers the formulator ([#33](https://github.com/addaix/raglab/pull/33))

## [0.2.20] - 2026-12-26

- A remembered artifact whose text changed is read, judged and stored with today's text ([#31](https://github.com/addaix/raglab/pull/31))

## [0.2.19] - 2026-12-25

- A refused memory is searched again, and memory journals only what a sweep added ([#29](https://github.com/addaix/raglab/pull/29))

## [0.2.18] - 2026-12-23

- Say which sources a search leaves out ([#26](https://github.com/addaix/raglab/pull/26))

## [0.2.5] - 2026-06-16

### Docs

- docs: rewrite README as an agent-serving guide to the Composable Search Agent ([#7](https://github.com/thorwhalen/raglab/pull/7))

## [0.2.4] - 2026-06-12

- Reranker at fan-in — rank-based cross-source merge (RRF) ([#4](https://github.com/thorwhalen/raglab/pull/4))

## [0.2.3] - 2026-06-12

### Added

- feat: LLM Formulator + Evaluator roles — turn on the back-edge ([#2](https://github.com/thorwhalen/raglab/pull/2)) ([#3](https://github.com/thorwhalen/raglab/pull/3))

## [0.2.2] - 2026-06-11

- 0.2.1:
- Initial wads scaffold for fresh raglab (v0.2.0)

### Added

- feat: Composable Search Agent foundation (ir_09) — roles, value types, SingleContextAgent ([#1](https://github.com/thorwhalen/raglab/pull/1))
