# CoT ablation – Gemma-4-31B-it

Arms: **Baseline** (agreed prompt, JSON only) and the four strategies of `data/cot_strategies.md`, which write their reasoning before `FINAL ANSWER: {json}` (up to 2048 new tokens): **Zero-shot CoT**, **Few-shot CoT**, **Structured CoT**, **Least-to-most**.

Nutrition = images with the correct labels given (20) and text questions (50); recognition = 20 images. With n = 20 most CIs are wide: treat a ranking without a significant difference as a tendency.

## Best strategy per sub-task

- **Open-set recognition:** Few-shot CoT (F1 0.659; CI of the difference to the baseline excludes 0)
- **Closed-set recognition:** Structured CoT (F1 0.886; not significantly different from the baseline)
- **Image nutrition:** Few-shot CoT (mean MAE change -19.7 % over the 4 nutrients; significant for no nutrient)
- **Text nutrition:** Structured CoT (mean MAE change -32.3 % over the 4 nutrients; significant for Energy, Fat)
- **Nutrition overall (image + text, the input to the CoT + RAG stage):** Few-shot CoT (mean MAE change -25.6 % over 8 task x nutrient cells). Ranking: Few-shot CoT (-25.6 %) < Least-to-most (-22.3 %) < Zero-shot CoT (-21.1 %) < Structured CoT (-13.4 %)

## Recognition (micro F1, 95 % bootstrap CI)

| task | arm | F1 [CI] | precision | recall | fully correct meals | ΔF1 vs baseline [CI] | review |
|---|---|---|---|---|---|---|---|
| open | Baseline | 0.568 [0.447, 0.700] | 0.568 | 0.568 | 6/20 |  | semantic |
| open | Zero-shot CoT | 0.545 [0.390, 0.702] | 0.545 | 0.545 | 6/20 | -0.023 [-0.095, +0.050] | semantic |
| open | Few-shot CoT | 0.659 [0.533, 0.786] | 0.659 | 0.659 | 8/20 | +0.091 [+0.022, +0.171] | semantic |
| open | Structured CoT | 0.591 [0.442, 0.750] | 0.591 | 0.591 | 8/20 | +0.023 [-0.073, +0.122] | semantic |
| open | Least-to-most | 0.591 [0.452, 0.739] | 0.591 | 0.591 | 8/20 | +0.023 [-0.048, +0.102] | semantic |
| closed | Baseline | 0.857 [0.750, 0.949] | 0.900 | 0.818 | 14/20 |  | semantic |
| closed | Zero-shot CoT | 0.874 [0.786, 0.955] | 0.884 | 0.864 | 14/20 | +0.016 [-0.057, +0.096] | semantic |
| closed | Few-shot CoT | 0.874 [0.774, 0.957] | 0.884 | 0.864 | 15/20 | +0.016 [+0.000, +0.049] | semantic |
| closed | Structured CoT | 0.886 [0.804, 0.957] | 0.886 | 0.886 | 15/20 | +0.029 [+0.000, +0.080] | semantic |
| closed | Least-to-most | 0.876 [0.792, 0.955] | 0.867 | 0.886 | 14/20 | +0.019 [-0.046, +0.097] | semantic |


## Nutrition: MAE / MAPE per arm

### Image nutrition (correct labels given, 20 meals)

| arm | valid | Energy MAE | Energy MAPE % | Carbs MAE | Carbs MAPE % | Protein MAE | Protein MAPE % | Fat MAE | Fat MAPE % | mean MAE change vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 20/20 | 171.9 | 51.1 | 18.6 | 50.6 | 7.8 | 54.0 | 11.8 | 150.4 |  |
| Zero-shot CoT | 20/20 | 153.4 | 38.1 | 14.3 | 34.5 | 7.3 | 50.8 | 10.1 | 87.9 | -13.4 % |
| Few-shot CoT | 20/20 | 142.0 | 39.6 | 13.2 | 31.9 | 7.4 | 47.9 | 8.5 | 114.8 | -19.7 % |
| Structured CoT | 20/20 | 184.9 | 50.5 | 20.5 | 50.6 | 9.0 | 51.6 | 10.4 | 126.3 | +5.6 % |
| Least-to-most | 20/20 | 149.0 | 35.3 | 12.7 | 30.9 | 7.2 | 49.0 | 9.0 | 55.9 | -18.7 % |


### Text nutrition (50 questions)

| arm | valid | Energy MAE | Energy MAPE % | Carbs MAE | Carbs MAPE % | Protein MAE | Protein MAPE % | Fat MAE | Fat MAPE % | mean MAE change vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 50/50 | 95.5 | 20.1 | 9.7 | 16.2 | 4.6 | 26.7 | 6.2 | 49.1 |  |
| Zero-shot CoT | 50/50 | 55.8 | 11.6 | 7.8 | 13.2 | 3.2 | 18.6 | 4.7 | 35.9 | -28.8 % |
| Few-shot CoT | 50/50 | 56.2 | 12.0 | 7.6 | 12.8 | 3.1 | 17.6 | 4.2 | 33.8 | -31.6 % |
| Structured CoT | 50/50 | 58.6 | 12.6 | 7.5 | 12.3 | 2.9 | 16.8 | 4.3 | 34.9 | -32.3 % |
| Least-to-most | 50/50 | 59.7 | 12.6 | 7.3 | 12.2 | 3.9 | 20.8 | 4.5 | 34.7 | -26.0 % |


## Paired change of the MAE vs. baseline

Cases valid in both arms; CI = paired bootstrap over cases; p = Wilcoxon signed-rank on the absolute errors, Holm-corrected within task x nutrient.

| task | nutrient | arm | n_paired | MAE_baseline | MAE_arm | change_pct | ci_low | ci_high | p_wilcoxon | p_holm | significant_0.05 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| image | Energy | Zero-shot CoT | 20 | 171.9 | 153.4 | -10.7 | -39.9 | 18.6 | 0.6 | 1.0 | False |
| image | Energy | Few-shot CoT | 20 | 171.9 | 142.0 | -17.4 | -43.8 | 10.0 | 0.2 | 0.9 | False |
| image | Energy | Structured CoT | 20 | 171.9 | 184.9 | 7.6 | -21.7 | 42.1 | 0.7 | 1.0 | False |
| image | Energy | Least-to-most | 20 | 171.9 | 149.0 | -13.3 | -36.5 | 13.0 | 0.2 | 0.9 | False |
| image | Carbs | Zero-shot CoT | 20 | 18.6 | 14.3 | -23.1 | -42.7 | -3.0 | 0.1 | 0.2 | False |
| image | Carbs | Few-shot CoT | 20 | 18.6 | 13.2 | -29.3 | -51.3 | -9.2 | 0.0 | 0.1 | False |
| image | Carbs | Structured CoT | 20 | 18.6 | 20.5 | 10.1 | -11.3 | 45.6 | 0.4 | 0.4 | False |
| image | Carbs | Least-to-most | 20 | 18.6 | 12.7 | -31.7 | -54.1 | -8.2 | 0.1 | 0.2 | False |
| image | Protein | Zero-shot CoT | 20 | 7.8 | 7.3 | -5.9 | -28.8 | 19.1 | 1.0 | 1.0 | False |
| image | Protein | Few-shot CoT | 20 | 7.8 | 7.4 | -4.4 | -25.8 | 20.2 | 0.8 | 1.0 | False |
| image | Protein | Structured CoT | 20 | 7.8 | 9.0 | 16.1 | -21.0 | 58.8 | 0.2 | 0.9 | False |
| image | Protein | Least-to-most | 20 | 7.8 | 7.2 | -6.8 | -32.4 | 21.1 | 0.9 | 1.0 | False |
| image | Fat | Zero-shot CoT | 20 | 11.8 | 10.1 | -14.0 | -48.0 | 15.5 | 0.2 | 0.3 | False |
| image | Fat | Few-shot CoT | 20 | 11.8 | 8.5 | -27.6 | -58.6 | 1.0 | 0.0 | 0.1 | False |
| image | Fat | Structured CoT | 20 | 11.8 | 10.4 | -11.6 | -44.0 | 20.4 | 0.4 | 0.4 | False |
| image | Fat | Least-to-most | 20 | 11.8 | 9.0 | -23.2 | -51.5 | 2.0 | 0.0 | 0.1 | False |
| text | Energy | Zero-shot CoT | 50 | 95.5 | 55.8 | -41.6 | -57.1 | -22.0 | 0.0 | 0.0 | True |
| text | Energy | Few-shot CoT | 50 | 95.5 | 56.2 | -41.2 | -57.0 | -19.5 | 0.0 | 0.0 | True |
| text | Energy | Structured CoT | 50 | 95.5 | 58.6 | -38.7 | -54.7 | -16.8 | 0.0 | 0.0 | True |
| text | Energy | Least-to-most | 50 | 95.5 | 59.7 | -37.5 | -54.2 | -14.0 | 0.0 | 0.0 | True |
| text | Carbs | Zero-shot CoT | 50 | 9.7 | 7.8 | -18.8 | -41.6 | 13.0 | 0.2 | 0.2 | False |
| text | Carbs | Few-shot CoT | 50 | 9.7 | 7.6 | -21.2 | -42.6 | 7.1 | 0.1 | 0.2 | False |
| text | Carbs | Structured CoT | 50 | 9.7 | 7.5 | -22.8 | -40.2 | 0.9 | 0.0 | 0.1 | False |
| text | Carbs | Least-to-most | 50 | 9.7 | 7.3 | -24.5 | -43.2 | -1.7 | 0.1 | 0.2 | False |
| text | Protein | Zero-shot CoT | 50 | 4.6 | 3.2 | -31.1 | -49.6 | -3.4 | 0.2 | 0.5 | False |
| text | Protein | Few-shot CoT | 50 | 4.6 | 3.1 | -31.7 | -54.2 | 5.9 | 0.2 | 0.5 | False |
| text | Protein | Structured CoT | 50 | 4.6 | 2.9 | -37.5 | -57.3 | -3.4 | 0.1 | 0.2 | False |
| text | Protein | Least-to-most | 50 | 4.6 | 3.9 | -14.1 | -42.9 | 32.2 | 0.7 | 0.7 | False |
| text | Fat | Zero-shot CoT | 50 | 6.2 | 4.7 | -23.7 | -42.6 | -1.2 | 0.0 | 0.0 | True |
| text | Fat | Few-shot CoT | 50 | 6.2 | 4.2 | -32.3 | -46.7 | -12.5 | 0.0 | 0.0 | True |
| text | Fat | Structured CoT | 50 | 6.2 | 4.3 | -30.0 | -45.4 | -8.4 | 0.0 | 0.0 | True |
| text | Fat | Least-to-most | 50 | 6.2 | 4.5 | -27.7 | -45.2 | -6.2 | 0.0 | 0.0 | True |


## Output reliability and cost

valid = usable answer (schema valid, not truncated); strict_format = clean JSON (baseline) or clean JSON right after `FINAL ANSWER:` (strategies); tokens = all stages (least-to-most: 2 turns).

| task | condition | answers | valid | strict_format | token_limit | median_tokens | mean_seconds |
|---|---|---|---|---|---|---|---|
| open | Baseline | 20 | 20 | 20 | 0 | 11 | 1 |
| closed | Baseline | 20 | 20 | 20 | 0 | 14 | 1 |
| image | Baseline | 20 | 20 | 1 | 0 | 54 | 3 |
| text | Baseline | 50 | 50 | 5 | 0 | 54 | 3 |
| open | Zero-shot CoT | 20 | 20 | 20 | 0 | 95 | 6 |
| open | Few-shot CoT | 20 | 20 | 20 | 0 | 88 | 5 |
| open | Structured CoT | 20 | 20 | 20 | 0 | 357 | 18 |
| open | Least-to-most | 20 | 20 | 20 | 0 | 342 | 17 |
| closed | Zero-shot CoT | 20 | 20 | 20 | 0 | 106 | 7 |
| closed | Few-shot CoT | 20 | 20 | 20 | 0 | 105 | 6 |
| closed | Structured CoT | 20 | 20 | 20 | 0 | 284 | 15 |
| closed | Least-to-most | 20 | 20 | 20 | 0 | 326 | 17 |
| image | Zero-shot CoT | 20 | 20 | 20 | 0 | 392 | 20 |
| image | Few-shot CoT | 20 | 20 | 20 | 0 | 574 | 29 |
| image | Structured CoT | 20 | 20 | 20 | 0 | 792 | 41 |
| image | Least-to-most | 20 | 20 | 20 | 0 | 1044 | 54 |
| text | Zero-shot CoT | 50 | 50 | 50 | 0 | 522 | 27 |
| text | Few-shot CoT | 50 | 50 | 50 | 0 | 466 | 25 |
| text | Structured CoT | 50 | 50 | 50 | 0 | 682 | 35 |
| text | Least-to-most | 50 | 50 | 50 | 0 | 954 | 49 |


