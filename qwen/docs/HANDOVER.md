# Handover to Alejandro

1. Add this directory as `qwen/` in the shared repository. Keep Gemma alongside it. Link the Qwen README from the repository's root README.
2. Preserve `results/final/01_Recognition_Open/*/vergleich.csv`. These are the final local human judgments. Do not replace them by server-side suggestions or run the historical evaluator in place over them.
3. Use `analysis/final_summary/summary.csv` for the reproducible Qwen summary. Closed-set uses exact scores; its old manual-review template flags are not human-review evidence.
4. The final result tree contains baseline + four CoTs for each task, and all four RAG strategies for each nutrition task. No historical `cot` folder is silently mixed in.
5. Add the original 20 images through an authorized course-data access route. They are not included in this handover. For GitHub, check permission to distribute the supplied workbooks, third-party scripts and USDA index. Model weights and virtual environments must not be committed.
6. Run `python scripts/verify_release.py` and the CPU summary command in README. Run the GPU preflight/one agreed smoke test only when inputs and environment are available. The portable inference wrapper is new and has not yet been GPU-validated.
7. Fill in the team member names/contributions and actual shared repository URL in the root README. No names, GitHub URL or blanket license were fabricated here.
8. For cross-model tables, align conditions, case IDs, scoring rules, failure policies and token budgets. The archived Gemma-related metadata describes provenance; it is not a new Gemma result.
9. The final group submission is a single ZIP with a report PDF (maximum 9 main-text pages for three members, excluding references/appendices), GitHub link, and presentation slides. One team member submits by 6 December 2026, 23:59, as specified in the supplied slide.

The original run scripts under `historical_sources/` are evidence and reference implementations. Their old account paths/comments remain unchanged. Use the portable `scripts/` + `slurm/` entry points for a new location.
