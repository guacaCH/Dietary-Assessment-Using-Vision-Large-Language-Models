# Data access and separation

The supplied Excel workbooks and USDA tables are included for the authorized group handover. Confirm redistribution permissions before making a public repository. There is no public dataset URL established in the supplied materials; do not invent one. A grader without the course files should obtain them from the project team or supervisor.

## Images (not bundled)

Copy the 20 original `Meal Images` files into `data/Meal_Images/` (underscore in this portable repository path). Keep original `.png` / `.jpg` filenames. Do not resave or resize them. Expected filenames and byte hashes are recorded in `protocol/trials.json`. On UBELIX you can instead pass `--image-dir "$HOME/diabetes-food/data/Meal Images"`.

## Tables and prompts

- `Images GT.xlsx`: image food labels, portion weights and reference nutrients. Used by evaluation, not fed wholesale to inference.
- `Questions 50.xlsx`: 50 text descriptions and evaluation targets. Only the descriptions/quantities are inference inputs.
- `closed_set_categories.json`: the 34 allowed labels with provenance.
- `FDC_USDA_subset.csv`: supplied USDA subset used, among other things, to substantiate the reference correction.
- `fdc_index.csv`: shared search index, distinct from the course subset. Inspect its recorded rows rather than conflating the two sources.
- `cot_strategies.md`: shared prompt definitions, retained verbatim.
- `CoT.md` and `shared_protocol/`: historical agreed-CoT protocol/provenance. These do not override the four final strategies in `protocol/trials.json`.
- `rag_references.json`: RAG evaluation targets; never passed to the inference runner.

Ground-truth correction: MEAL13 Chicken Curry carbohydrates = 73.66953466 g × 6.54 / 100 ≈ 4.81799 g, replacing ≈481.79876 g. The mashed potato component is unchanged. Original Excel bytes remain unchanged. RAG targets use the frozen reference JSON from that production run; non-RAG references are recalculated by the retained original reference loader.
