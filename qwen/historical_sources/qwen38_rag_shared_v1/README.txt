Qwen CoT+RAG with the colleague's shared FDC index — version 1

PURPOSE
Run 20 image nutrient tasks and 50 text nutrient tasks in one UBELIX batch.
Use ONLY the supplied fdc_index.csv (5,431 entries). Preserve all existing runs.
This aligns the data source, not yet the colleague's unknown search/prompt method.
No recognition reruns. No baseline or CoT-only reruns.

UBELIX, from ~/diabetes-food:
module load Python/3.11.3-GCCcore-12.3.0
tar -xzf qwen38_rag_shared_v1.tar.gz
.venv-qwen38/bin/python qwen38_rag_shared_v1/submit.py

Uses the existing model and environment. No download or installation needed.
CPU preparation checks hashes of the old inference inputs/protocol, all images,
model receipt, and the supplied index. It freezes candidate selection and prompts
before submitting one GPU job. Use --prepare-only to export contexts without a job.

SOURCE RUN (inputs and evaluation targets retained):
results/Qwen3.8-27B/Ergaenzung_20261024T091230Z

NEW RESULTS:
results/Qwen3.8-27B/RAG_Shared_FDC_v1_<UTC>/
  03_Nutrition_Image/cot_rag/antworten/MEALxx.json
  03_Nutrition_Image/cot_rag/vergleich.csv
  03_Nutrition_Image/cot_rag/kennzahlen.json
  04_Nutrition_Text/cot_rag/antworten/Qxxx.json
  04_Nutrition_Text/cot_rag/vergleich.csv
  04_Nutrition_Text/cot_rag/kennzahlen.json
  shared_context_for_gemma.zip
  00_status.json
  _details/ (frozen inputs, protocols, source code, candidate audit, reference files)

WHAT CHANGED
Corpus changes from 150 to 5,431 entries; no previous supplements.
Name search remains query-token coverage followed by BM25, top 3.
Image prompts retain V2 JSON instructions; text prompts retain the earlier text
RAG structure. Context source description is updated. Model, CoT cue, image
settings, greedy decoding, and 256-token output limit remain unchanged.
MEAL13 evaluation correction is retained; original Excel is not modified.
Only per-100-g composition values are given to the model, not image weights or
reference meal totals. Text portion amounts are part of the original questions.

ALIGNMENT WITH GEMMA
The CSV does not identify Gemma's search algorithm, top-k or final prompts.
This run must be labeled 'same FDC corpus, Qwen retrieval protocol' until matched.
Share shared_context_for_gemma.zip with the colleague. It contains exact selected
records, prompts and input hashes without evaluation targets. Compare to his
actual contexts, or use these frozen contexts for both future runs.

VALIDATION AND FAILURE BEHAVIOR
Missing/nonfinite index values and duplicate IDs cause an error, not zero-fill.
Image hashes and model revision are checked. Frozen inputs are rechecked at GPU
startup. An answer reaching the token limit remains a recorded failure; no silent
retry or manual answer replacement. The evaluator reports all coverage and rejects
partial or non-strict-JSON results as a fully successful batch. Metrics on partial
coverage are not suitable for a full-set comparison. GPU execution cannot be
validated locally; check UBELIX logs after the job finishes.

RETRIEVAL REVIEW (no silent manual corrections)
On the larger corpus, the existing top-3 name search has known imperfect matches:
'Apple' returns Pie, apple / Cobbler, apple / Crisp, apple; 'Banana' ranks Banana
split first; 'Tofu' ranks Soup, miso or tofu first. These are retrieval limitations,
not verified correct nutrient matches. They remain unchanged to preserve the
reported shared search protocol. A future matching correction must be applied to
both models and versioned separately. Check the exported candidates with Gemma.
The user reports that the colleague adapted remaining settings to match Qwen;
this package records that statement separately from an independent verification.
