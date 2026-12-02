# Evaluation results F-4b-judge

67 questions, split=test, LLM=general, evaluate=judge-4b

Values are means with bootstrap 95% CIs.

| System | recall_at_5 | context_recall | mrr | citation_precision | faithfulness | answer_relevance | correctness | correct_abstention | false_refusal | latency_ms | llm_calls | tokens | cost_usd | rounds | evaluate_ms | evaluate_calls | evaluate_malformed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F | 0.81 [0.71-0.91] | 0.85 [0.75-0.93] | 0.64 [0.54-0.74] | 0.49 [0.39-0.58] | 0.97 [0.94-0.99] | 0.95 [0.91-0.99] | 0.91 [0.84-0.97] | 1.00 [1.00-1.00] | 0.09 [0.02-0.17] | 28.6s (median) | 3.90 [3.67-4.13] | 4722 | 0.0000 | 1.46 [1.34-1.58] | 5.1s (median) | 1.45 [1.33-1.57] | 0.01 [0.00-0.04] |
