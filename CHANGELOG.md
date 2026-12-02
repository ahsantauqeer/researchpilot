# Changelog

## v0.2.0 (2026-12-02)

### Added
- **`EVALUATE_MODEL` setting**: the model for the evaluate (evidence judge) step only, overriding
  `LLM_FAST_MODEL` there. This is the switch between the v0.1 judge (`judge-4b`) and the distilled
  1.5B judge (`judge`) when ResearchPilot runs through the LLMOps gateway.
- Every LLM call is tagged with its step (`role` = plan | evaluate | refine | answer); `LLMUsage.role`
  records it, and the evaluation harness reports evaluate-step time, calls and malformed verdicts per question.
- `app.llm.build_messages()`: the exact messages for a structured call, public so the rp-judge project
  trains and serves the student on byte-identical prompts.
- Evaluation harness: `--label` (names the results folder), medians in `summary.json`, the evaluate
  model recorded in the summary. Variant **F-judge** = system F run with `EVALUATE_MODEL=judge`.
- GitHub Actions: lint (ruff) and the offline test suite on Python 3.11 and 3.12.
- 7 tests (`tests/test_evaluate_model.py`).
- `/health` reports `evaluate_model`; the UI header shows the active judge next to the model.
- Gold question set: 67 questions on 8 test papers (`evaluation/questions.jsonl`, `data/papers_gold`).
- Level 2 result (README): with `EVALUATE_MODEL=judge` the median time per question falls from 29 s to 6 s, with
  answer quality unchanged (87.9% vs 84.5% correct, p = 0.73).

### Fixed
- A failed LLM call (timeout, HTTP error, gateway deadline) no longer crashes a run. It raises
  `LLMUnavailableError`, a subclass of `LLMOutputError`, so each step degrades as it already did for bad
  output (evaluate counts it as insufficient); the trace marks it `unavailable`.

### Not included
- The systems A-F results table on the gold set (only system F was re-run for this release).

## v0.1.0

MVP: ingestion, hybrid retrieval with reranking, bounded LangGraph agent, verified citations,
abstention, prompt-injection defences, FastAPI + Streamlit, LangSmith tracing, evaluation harness.
