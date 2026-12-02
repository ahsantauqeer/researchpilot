# Evaluation results F-judge

67 questions, split=test, LLM=general, evaluate=judge

Values are means with bootstrap 95% CIs.

| System | recall_at_5 | context_recall | mrr | citation_precision | faithfulness | answer_relevance | correctness | correct_abstention | false_refusal | latency_ms | llm_calls | tokens | cost_usd | rounds | evaluate_ms | evaluate_calls | evaluate_malformed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F | 0.83 [0.72-0.91] | 0.85 [0.76-0.93] | 0.64 [0.54-0.74] | 0.52 [0.42-0.61] | 0.99 [0.99-1.00] | 0.98 [0.96-1.00] | 0.93 [0.88-0.97] | 1.00 [1.00-1.00] | 0.05 [0.00-0.12] | 5.8s (median) | 3.39 [3.21-3.60] | 4048 | 0.0000 | 1.19 [1.10-1.30] | 0.5s (median) | 1.19 [1.10-1.30] | 0.00 [0.00-0.00] |
