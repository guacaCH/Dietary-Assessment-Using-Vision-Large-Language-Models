# Methodology and provenance

No model training or fine-tuning was performed. The original pipeline used pretrained Qwen weights, prompt construction, image processing, autoregressive inference, JSON extraction and task-specific evaluation.

## Final source selection

- Baselines: retained historical outputs bundled in the user-approved local results. Image baselines originated in the replay package; the text baseline originated in the remaining-task package.
- Four CoT strategies: 4096-token job 22113763, with local reviewed recognition CSVs taking precedence over server-side suggestions.
- Four CoT + RAG strategies: job 23329711, dated 24 November 2026. Local zero-shot RAG comparisons are preserved. Missing zero-shot raw records/configuration and the other three strategies per nutrition task were supplied from the complete production archive.
- Older agreed JSON-only CoT and 2048-token runs are historical, not final comparison conditions.

## Retrieval

The final runner consumes frozen candidate text; it performs no live FoodData Central request and no new lexical search. Candidate sources and per-case contexts are visible in production `retrieval.json`, the RAG package's `data/provenance.json`, and `protocol/trials.json`.

Earlier name-search preparation is retained in `historical_sources/qwen38_rag_shared_v1/` and `qwen38_rag_usda_names_v2/`. The latter uses detailed `USDA Entry` descriptions for image queries, normalized exact description matches followed by lexical neighbors, top-three candidates, and documented generic fallbacks for two missing descriptions. Text queries are extracted from food descriptions around the stated gram amounts. Do not assume that all historical retrieval versions used the same corpus or selection rule. The exact final supplied contexts, rather than a reconstructed new search, are authoritative for replay.

The packaging process does not improve candidate relevance, fix the agreed prompt's heuristics, or change reference labels. Such changes would define new experiments. Full preparation source is supplied so the lineage can be inspected, while frozen context makes the final experiment replay independent of future database changes.

## Reproduction levels

1. **Numerical reproduction:** recompute final metrics from unchanged submitted comparison tables. Standard-library script, tested during packaging.
2. **Evaluation reproduction:** reparse saved raw answers and recalculate machine-scored nutrition/closed-set metrics with the supplied references. Tested during packaging.
3. **Inference replay:** run the exact frozen user prompts on the recorded model revision. The new portable wrapper preserves the protocol but requires the original images, weights and a suitable GPU. No new GPU inference was run during packaging.

Recorded model identity comes from the supplied download receipt. Architecture fields come from the supplied model config. The current environment snapshot is not proof of the environment of every earlier run, so historical snapshots are retained separately.
