# Packaging validation (26 November 2026)

- 28 final conditions and 830 saved final-response records assembled.
- All 22 local top-level comparison CSVs preserved byte-for-byte.
- 550 local non-RAG raw answers matched the corresponding UBELIX raw answers.
- Missing RAG records/configuration filled from the complete 23329711 archive; no new inference.
- All 830 raw answers reparse to the saved parsed objects and schema validity using the original parsers.
- All 18 nutrition condition MAEs independently reproduced from raw answers and evaluation references within 1e-5.
- All five closed-set exact F1 values independently reproduced.
- All 28 summary tables recalculated from comparison CSVs with zero metric consistency warnings.
- Four CPU unit tests passed, including reference correction, trial coverage and stage counts.
- Text-CoT frozen-input preflight passed for 200 cases; Slurm script passed Bash syntax validation.
- Plot-generation script executed successfully.
- No GPU inference or original-image preflight was performed during packaging. The images were not supplied here.
- Package installation and remote model download were not performed during packaging. Version claims come from supplied production/current snapshots.

These checks validate arithmetic, data lineage and local code behavior. They do not establish scientific accuracy of model outputs or certify a new GPU execution.
