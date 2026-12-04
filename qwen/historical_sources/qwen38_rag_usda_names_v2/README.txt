Qwen image CoT+RAG: USDA Entry names v2

On UBELIX, from ~/diabetes-food:
module load Python/3.11.3-GCCcore-12.3.0
tar -xzf qwen38_rag_usda_names_v2.tar.gz
.venv-qwen38/bin/python qwen38_rag_usda_names_v2/submit.py

Runs only the 20 image nutrient tasks. Existing model, environment and source
run Ergaenzung_20261024T091230Z are reused. No downloads or new dependencies.
All previous results and text experiments remain unchanged.

New results:
results/Qwen3.8-27B/RAG_USDA_Names_v2_<UTC>/
  03_Nutrition_Image/cot_rag/antworten/MEALxx.json
  03_Nutrition_Image/cot_rag/vergleich.csv
  03_Nutrition_Image/cot_rag/kennzahlen.json
  00_status.json
  shared_context_for_gemma.zip
  _details/prepared/retrieval_candidates.csv
  _details/prepared/retrieval_review.json

What changes:
Queries use full USDA Entry descriptions from food_categories.csv. Exact
case/punctuation/whitespace-normalized description matches rank first; existing
lexical ranking supplies neighbors, up to three entries per food as before.
32/34 distinct descriptions match exactly. Missing tofu and Thai coconut curry
receive documented generic name alternatives (see GEMMA_README.txt), and this
limitation is disclosed to the model. No extra corpus rows or GT portion weights.
The known Pancake ID mismatch is bypassed by name lookup, not silently edited.
Original Excel and reference totals remain unchanged.

Same image V2 system/final JSON instructions and minimal CoT; 256-token limit,
greedy decoding, model revision and image handling unchanged. Alternative-source
warnings are additional context. This is a changed retrieval condition; detailed
USDA names contain more information than the previous short label searches.
Do not present it as a pure model improvement or an exact Gemma replication until
actual contexts are checked. Gemma may need the same changes for comparison.

CPU preparation validates source hashes, category-to-input labels, index values,
model receipt and image hashes. It freezes all candidates and model messages.
A single batch performs inference and evaluation. Raw answers, format failures,
and token-limit failures are preserved. No silent retry, repair or cherry-picking.
Use --prepare-only to create context exports without submitting a GPU job.
