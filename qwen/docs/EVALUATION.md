# Evaluation policy

## Frozen final outputs

The authoritative hand-reviewed open-set tables are those supplied in `OneDrive_2026-11-26.zip`. These CSV files, including existing notes, are unchanged. Their 100 rows cover baseline and four CoT conditions. `Richtig` gives the number of correct reference items; `Zu_allgemein` does not receive full credit. TP = Richtig, FP = number of predictions − TP, FN = number of references − TP. Micro precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Whole-meal accuracy requires no FP or FN.

The closed-set baseline uses exact allowed-category matching. The four CoT folders contain legacy unreviewed manual-template flags, as well as machine-verifiable exact category scores under `_details/evaluation_exact_v1/`. The final summary uses the latter. It does not remove those flags or claim human review. Invalid category selections and truncated final outputs are treated as empty predictions under the ablation scoring rule. The baseline's historical evaluator is retained separately; any comparison must acknowledge implementation details in its recorded rules.

## Nutrition

MAE = mean absolute prediction − reference error. Energy is in kcal and macronutrients in grams. MAPE = mean 100 × absolute error / absolute reference, excluding zero references only from MAPE. Missing, invalid or final-stage-truncated answers are excluded from error means but remain in the coverage denominator. Report n/N beside errors. First-stage truncation is recorded separately in multi-stage runs.

Submitted CSV files use both wide and long formats and may contain decimal commas and German Boolean values. `summarize_final.py` handles these formats and writes a new summary without editing the source files. Fresh-run evaluation writes into a different directory.

## Format compliance

JSON-only baselines and CoT with a `FINAL ANSWER:` JSON suffix have different output contracts. A parsed fallback is not the same as strict format compliance. Both original parser implementations are included. Do not call a valid extracted JSON answer evidence of correct reasoning or correct nutrition.

## Comparing models

Use identical case IDs, category lists, reference corrections and semantic review rules. Always show coverage. If two conditions have different failures, also compare on their common valid case subset before claiming an improvement. Do not pool kcal and grams into one MAE. Do not label the best strategy on this small test sample as a confirmed general winner.
