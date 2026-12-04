Shared retrieval context for Qwen/Gemma alignment

This folder contains the actual input messages and USDA candidates prepared for
20 image nutrient cases and 50 text nutrient questions. It contains NO image
reference weights or meal nutrient targets. Text amounts already present in the
original questions are retained.

The supplied fdc_index.csv has 5,431 unique FDC records. This is the only corpus.
No old subset/supplement is merged in. Nutrients are interpreted as per 100 g.
Search: the existing Qwen name-based query-token-coverage/BM25 method, top 3
per food mention, with fixed name expansions. It has NOT been verified to match
the search used for the existing Gemma experiment. A shared CSV alone does not
make the retrieved contexts identical.

For exact context alignment:
- Compare retrieval.json or retrieval_candidates.csv against Gemma's actual
  selected FDC IDs and nutrient values, by case and food mention.
- contexts.json contains the exact reference text supplied to Qwen.
- messages.json contains exact system/user text, with generic image placeholders.
- inference_inputs.json maps each case to its image path/hash or original question.
- protocol.json documents model-independent wording and Qwen decoding settings.
- manifest.json gives file hashes.

If Gemma is rerun, use these same candidate blocks and user/system instructions;
attach the corresponding image and adapt ONLY to Gemma's native chat-template
syntax. Document unavoidable template or system-role adaptation explicitly.
Keep evaluation-reference files out of inference.

Image uses the earlier V2 system/final JSON instruction. Text retains the earlier
text-RAG prompt without a system message. This preserves each task's previous
Qwen setting while changing the corpus; it is not a claim that Gemma used these
prompts before. Native thinking remains off in Qwen; compare reasoning settings.

If the historical Gemma retrieval must be replicated instead, provide its
retrieval code or per-case context export before claiming an identical protocol.
Do not describe this run as identical to the old Gemma run until that check passes.
