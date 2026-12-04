# Model comparison – food recognition and nutrient estimation

Models: Qwen3.8-27B, Gemma-4-31B-it. Metrics recomputed from the raw answer files with the shared rules (strict JSON parsing; invalid / truncated answers excluded from MAE/MAPE and counted as empty predictions for recognition; MEAL13 carbohydrate correction).


## Ground truth

Reference values the estimates are compared against (full list per meal / question: `tables/ground_truth.csv`).

| task | n | Energy (kcal) mean [min, max] | Carbs (g) mean [min, max] | Protein (g) mean [min, max] | Fat (g) mean [min, max] |
|---|---|---|---|---|---|
| Image | 20 | 431.8 [101.2, 1074.7] | 46.0 [13.6, 124.3] | 18.5 [3.6, 38.0] | 19.5 [0.9, 71.1] |
| Text | 50 | 508.8 [203.0, 1132.0] | 58.2 [12.5, 141.1] | 22.7 [1.6, 66.3] | 19.4 [0.4, 55.1] |


Image task, per meal:

| meal | foods | Energy (kcal) | Carbs (g) | Protein (g) | Fat (g) |
|---|---|---|---|---|---|
| MEAL00 | Mashed Potato with gravy; Pork Tenderloin | 311.9 | 22.4 | 33.1 | 9.7 |
| MEAL01 | Cheddar Cheese (Cubes); Mashed Potato with gravy; Scrambled Egg | 536.4 | 24.4 | 25.6 | 37.7 |
| MEAL02 | Roast Beef; Baked Beans; Roll, white, hard (bread roll) | 338.4 | 25.3 | 34.8 | 11.3 |
| MEAL03 | Scrambled Egg; Bread, pita, whole wheat; Hamburger | 351.3 | 23.3 | 20.5 | 19.5 |
| MEAL04 | Bran Muffin; Red Grapes; Grilled Chicken breast | 285.3 | 37.9 | 19.5 | 6.7 |
| MEAL05 | Green Beans; Fish Patty | 217.9 | 14.4 | 11.5 | 12.6 |
| MEAL06 | Apple; Roll, white, hard (bread roll); Tuna | 101.2 | 13.6 | 9.2 | 1.1 |
| MEAL07 | Baked Beans; Pork Tenderloin; Tofu | 283.4 | 18.2 | 38.0 | 7.0 |
| MEAL08 | Apple; Peanut Butter; Pancake | 367.3 | 26.5 | 11.8 | 25.7 |
| MEAL09 | Green Beans; Hamburger | 242.1 | 19.6 | 12.5 | 12.3 |
| MEAL10 | Thai Chicken Curry; Rice | 546.3 | 85.2 | 27.4 | 9.4 |
| MEAL11 | Pasta; Stew (beef/pork) | 397.9 | 63.0 | 20.6 | 6.3 |
| MEAL12 | Couscous; Falafel | 1074.7 | 89.6 | 20.7 | 71.1 |
| MEAL13 | Chicken Curry; Mashed Potato | 261.9 | 33.1 | 8.2 | 11.3 |
| MEAL14 | Donut with chocolate icing; Banana | 429.2 | 71.3 | 4.0 | 14.3 |
| MEAL15 | Samosa | 465.0 | 49.7 | 7.7 | 26.2 |
| MEAL16 | Lasagna( with meat ) | 643.6 | 74.9 | 34.5 | 23.0 |
| MEAL17 | Blueberry pie | 574.9 | 72.7 | 5.4 | 29.7 |
| MEAL18 | Croissant; Apple | 1063.5 | 124.3 | 20.9 | 53.4 |
| MEAL19 | Sushi; Apple | 143.9 | 29.6 | 3.6 | 0.9 |


## Recognition (95 % bootstrap CI)

| model | task | condition | P / R | F1 [95% CI] | Fully correct meals | tp | fp | fn |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | Open set | Baseline | 50.0 / 54.5 | 52.2 [36.9, 68.8] | 35 % [15, 55] | 24 | 24 | 20 |
| Qwen3.8-27B | Open set | CoT | 70.5 / 70.5 | 70.5 [59.1, 82.9] | 45 % [25, 70] | 31 | 13 | 13 |
| Qwen3.8-27B | Closed set | Baseline | 81.8 / 81.8 | 81.8 [71.1, 92.5] | 65 % [45, 85] | 36 | 8 | 8 |
| Qwen3.8-27B | Closed set | CoT | 84.1 / 84.1 | 84.1 [75.0, 92.9] | 65 % [45, 85] | 37 | 7 | 7 |
| Gemma-4-31B-it | Open set | Baseline | 56.8 / 56.8 | 56.8 [44.7, 70.0] | 30 % [10, 50] | 25 | 19 | 19 |
| Gemma-4-31B-it | Open set | CoT | 63.6 / 63.6 | 63.6 [53.3, 74.5] | 30 % [10, 50] | 28 | 16 | 16 |
| Gemma-4-31B-it | Closed set | Baseline | 90.0 / 81.8 | 85.7 [75.0, 94.9] | 70 % [50, 90] | 36 | 4 | 8 |
| Gemma-4-31B-it | Closed set | CoT | 88.6 / 88.6 | 88.6 [80.4, 95.7] | 75 % [55, 90] | 39 | 5 | 5 |


## Nutrient estimation (95 % bootstrap CI)


### Image task

| model | condition | nutrient | valid | mean est. / GT | MAE [95% CI] | MAPE % [95% CI] | bias | lins_ccc | ±20 % |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | Baseline | Energy (kcal) | 20/20 | 484.6 / 431.8 | 221.2 [150.7, 302.3] | 66.8 [39.9, 101.5] | 52.85 | 0.14 | 25 % |
| Qwen3.8-27B | Baseline | Carbs (g) | 20/20 | 51.0 / 46.0 | 22.2 [14.3, 31.0] | 64.2 [40.7, 90.2] | 5.08 | 0.43 | 35 % |
| Qwen3.8-27B | Baseline | Protein (g) | 20/20 | 23.8 / 18.5 | 8.2 [5.3, 11.4] | 72.2 [41.0, 109.1] | 5.34 | 0.57 | 35 % |
| Qwen3.8-27B | Baseline | Fat (g) | 20/20 | 20.2 / 19.5 | 11.5 [6.9, 16.9] | 163.0 [55.1, 312.2] | 0.75 | 0.31 | 15 % |
| Qwen3.8-27B | CoT | Energy (kcal) | 20/20 | 532.9 / 431.8 | 251.3 [187.2, 322.6] | 79.8 [50.1, 118.2] | 101.14 | 0.13 | 10 % |
| Qwen3.8-27B | CoT | Carbs (g) | 20/20 | 51.3 / 46.0 | 22.1 [14.2, 30.8] | 62.4 [38.8, 88.7] | 5.34 | 0.48 | 30 % |
| Qwen3.8-27B | CoT | Protein (g) | 20/20 | 26.0 / 18.5 | 10.1 [6.7, 13.9] | 81.1 [46.2, 123.9] | 7.48 | 0.53 | 30 % |
| Qwen3.8-27B | CoT | Fat (g) | 20/20 | 23.6 / 19.5 | 13.5 [9.4, 18.2] | 188.3 [71.9, 348.3] | 4.12 | 0.33 | 10 % |
| Qwen3.8-27B | CoT + RAG | Energy (kcal) | 20/20 | 447.1 / 431.8 | 183.7 [115.6, 260.4] | 61.1 [31.8, 101.5] | 15.35 | 0.32 | 30 % |
| Qwen3.8-27B | CoT + RAG | Carbs (g) | 20/20 | 40.5 / 46.0 | 20.9 [12.0, 30.8] | 58.3 [31.4, 94.2] | -5.45 | 0.33 | 30 % |
| Qwen3.8-27B | CoT + RAG | Protein (g) | 20/20 | 20.5 / 18.5 | 7.1 [4.4, 9.9] | 50.7 [29.3, 76.6] | 2.00 | 0.66 | 35 % |
| Qwen3.8-27B | CoT + RAG | Fat (g) | 20/20 | 18.1 / 19.5 | 6.9 [3.5, 11.0] | 73.7 [31.8, 130.3] | -1.35 | 0.74 | 35 % |
| Gemma-4-31B-it | Baseline | Energy (kcal) | 20/20 | 457.0 / 431.8 | 171.9 [108.8, 238.3] | 51.1 [28.8, 83.3] | 25.20 | 0.38 | 30 % |
| Gemma-4-31B-it | Baseline | Carbs (g) | 20/20 | 41.5 / 46.0 | 18.6 [11.6, 26.6] | 50.6 [27.9, 80.8] | -4.45 | 0.48 | 35 % |
| Gemma-4-31B-it | Baseline | Protein (g) | 20/20 | 23.3 / 18.5 | 7.8 [5.3, 10.4] | 54.0 [35.3, 75.9] | 4.83 | 0.69 | 25 % |
| Gemma-4-31B-it | Baseline | Fat (g) | 20/20 | 22.1 / 19.5 | 11.8 [8.3, 15.6] | 150.4 [65.7, 274.4] | 2.70 | 0.46 | 5 % |
| Gemma-4-31B-it | CoT | Energy (kcal) | 20/20 | 466.2 / 431.8 | 167.7 [110.2, 226.1] | 50.7 [28.5, 85.2] | 34.45 | 0.47 | 30 % |
| Gemma-4-31B-it | CoT | Carbs (g) | 20/20 | 43.1 / 46.0 | 17.3 [11.2, 24.2] | 47.9 [27.2, 77.4] | -2.80 | 0.61 | 25 % |
| Gemma-4-31B-it | CoT | Protein (g) | 20/20 | 22.6 / 18.5 | 7.1 [5.1, 9.1] | 50.9 [34.1, 70.4] | 4.08 | 0.73 | 30 % |
| Gemma-4-31B-it | CoT | Fat (g) | 20/20 | 22.8 / 19.5 | 11.9 [8.2, 16.0] | 163.1 [62.2, 316.9] | 3.30 | 0.47 | 10 % |
| Gemma-4-31B-it | CoT + RAG | Energy (kcal) | 19/20 | 413.0 / 431.8 | 157.3 [100.1, 221.7] | 46.7 [25.6, 81.5] | -20.61 | 0.49 | 26 % |
| Gemma-4-31B-it | CoT + RAG | Carbs (g) | 19/20 | 38.3 / 46.0 | 21.4 [13.9, 30.1] | 56.5 [36.1, 88.0] | -6.75 | 0.40 | 5 % |
| Gemma-4-31B-it | CoT + RAG | Protein (g) | 19/20 | 18.9 / 18.5 | 6.3 [4.2, 8.6] | 42.3 [27.6, 62.2] | 0.51 | 0.73 | 21 % |
| Gemma-4-31B-it | CoT + RAG | Fat (g) | 19/20 | 18.8 / 19.5 | 8.2 [4.6, 12.3] | 74.1 [35.4, 136.0] | -1.32 | 0.64 | 32 % |


### Text task

| model | condition | nutrient | valid | mean est. / GT | MAE [95% CI] | MAPE % [95% CI] | bias | lins_ccc | ±20 % |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | Baseline | Energy (kcal) | 50/50 | 573.3 / 508.8 | 117.0 [84.2, 154.4] | 22.4 [16.6, 29.0] | 64.50 | 0.78 | 60 % |
| Qwen3.8-27B | Baseline | Carbs (g) | 50/50 | 56.9 / 58.2 | 11.7 [8.9, 14.7] | 20.9 [16.0, 26.0] | -1.32 | 0.80 | 60 % |
| Qwen3.8-27B | Baseline | Protein (g) | 50/50 | 23.7 / 22.7 | 5.5 [4.0, 7.0] | 27.2 [21.0, 34.1] | 1.06 | 0.89 | 46 % |
| Qwen3.8-27B | Baseline | Fat (g) | 50/50 | 22.9 / 19.4 | 8.3 [6.3, 10.4] | 53.3 [39.6, 68.7] | 3.57 | 0.69 | 30 % |
| Qwen3.8-27B | CoT | Energy (kcal) | 50/50 | 584.2 / 508.8 | 134.5 [98.3, 174.8] | 25.9 [19.5, 33.1] | 75.44 | 0.73 | 52 % |
| Qwen3.8-27B | CoT | Carbs (g) | 50/50 | 56.2 / 58.2 | 12.4 [9.9, 15.2] | 21.8 [17.9, 25.8] | -1.96 | 0.81 | 54 % |
| Qwen3.8-27B | CoT | Protein (g) | 50/50 | 24.3 / 22.7 | 5.9 [4.3, 7.7] | 29.3 [22.2, 37.4] | 1.63 | 0.87 | 48 % |
| Qwen3.8-27B | CoT | Fat (g) | 50/50 | 24.4 / 19.4 | 10.0 [7.1, 13.6] | 58.4 [41.9, 77.9] | 5.07 | 0.58 | 28 % |
| Qwen3.8-27B | CoT + RAG | Energy (kcal) | 50/50 | 506.5 / 508.8 | 70.3 [51.9, 91.3] | 13.2 [10.3, 16.4] | -2.22 | 0.91 | 76 % |
| Qwen3.8-27B | CoT + RAG | Carbs (g) | 50/50 | 52.7 / 58.2 | 7.8 [5.5, 10.4] | 12.5 [9.2, 16.2] | -5.52 | 0.86 | 80 % |
| Qwen3.8-27B | CoT + RAG | Protein (g) | 50/50 | 22.5 / 22.7 | 1.6 [0.9, 2.3] | 9.2 [5.8, 13.3] | -0.16 | 0.98 | 90 % |
| Qwen3.8-27B | CoT + RAG | Fat (g) | 50/50 | 18.7 / 19.4 | 2.1 [1.3, 3.1] | 10.6 [7.2, 14.4] | -0.68 | 0.95 | 82 % |
| Gemma-4-31B-it | Baseline | Energy (kcal) | 50/50 | 573.9 / 508.8 | 95.5 [72.5, 119.3] | 20.1 [15.2, 25.2] | 65.16 | 0.86 | 62 % |
| Gemma-4-31B-it | Baseline | Carbs (g) | 50/50 | 55.5 / 58.2 | 9.7 [7.0, 13.0] | 16.2 [12.9, 19.9] | -2.68 | 0.78 | 66 % |
| Gemma-4-31B-it | Baseline | Protein (g) | 50/50 | 25.8 / 22.7 | 4.6 [3.2, 6.1] | 26.7 [19.7, 34.4] | 3.12 | 0.92 | 56 % |
| Gemma-4-31B-it | Baseline | Fat (g) | 50/50 | 23.9 / 19.4 | 6.2 [4.7, 7.9] | 49.1 [33.1, 69.3] | 4.57 | 0.81 | 42 % |
| Gemma-4-31B-it | CoT | Energy (kcal) | 50/50 | 561.7 / 508.8 | 96.8 [71.6, 124.6] | 20.4 [15.0, 26.4] | 52.90 | 0.83 | 60 % |
| Gemma-4-31B-it | CoT | Carbs (g) | 50/50 | 56.4 / 58.2 | 10.9 [7.7, 14.9] | 18.3 [13.9, 23.7] | -1.85 | 0.74 | 66 % |
| Gemma-4-31B-it | CoT | Protein (g) | 50/50 | 25.6 / 22.7 | 4.3 [3.0, 5.8] | 26.3 [19.1, 34.6] | 2.93 | 0.93 | 56 % |
| Gemma-4-31B-it | CoT | Fat (g) | 50/50 | 22.7 / 19.4 | 6.0 [4.6, 7.5] | 44.4 [31.5, 58.8] | 3.29 | 0.80 | 42 % |
| Gemma-4-31B-it | CoT + RAG | Energy (kcal) | 48/50 | 514.6 / 508.8 | 19.1 [10.9, 28.6] | 3.3 [1.9, 5.0] | 2.52 | 0.99 | 96 % |
| Gemma-4-31B-it | CoT + RAG | Carbs (g) | 48/50 | 59.3 / 58.2 | 2.4 [1.2, 3.8] | 3.3 [1.8, 4.9] | 0.76 | 0.97 | 96 % |
| Gemma-4-31B-it | CoT + RAG | Protein (g) | 48/50 | 22.0 / 22.7 | 1.2 [0.4, 2.4] | 5.2 [2.0, 9.2] | -0.99 | 0.97 | 94 % |
| Gemma-4-31B-it | CoT + RAG | Fat (g) | 48/50 | 19.6 / 19.4 | 1.0 [0.6, 1.6] | 5.9 [3.3, 9.1] | 0.04 | 0.98 | 90 % |


## Paired tests

Wilcoxon signed-rank on per-case absolute errors (only cases valid in both arms), Holm-corrected within each task × nutrient. With 20 images the power is low: a non-significant difference is **not** evidence that two configurations are equal.

| task | nutrient | arm_a | arm_b | n_paired | MAE_a | MAE_b | p_wilcoxon | p_holm | significant_0.05 |
|---|---|---|---|---|---|---|---|---|---|
| Image | Energy | Qwen3.8-27B Baseline | Qwen3.8-27B CoT | 20 | 221 | 251 | 0.0418 | 0.334 | False |
| Image | Energy | Qwen3.8-27B CoT | Qwen3.8-27B CoT + RAG | 20 | 251 | 184 | 0.0759 | 0.531 | False |
| Image | Energy | Qwen3.8-27B Baseline | Qwen3.8-27B CoT + RAG | 20 | 221 | 184 | 0.779 | 1 | False |
| Image | Energy | Gemma-4-31B-it Baseline | Gemma-4-31B-it CoT | 20 | 172 | 168 | 0.868 | 1 | False |
| Image | Energy | Gemma-4-31B-it CoT | Gemma-4-31B-it CoT + RAG | 19 | 161 | 157 | 0.906 | 1 | False |
| Image | Energy | Gemma-4-31B-it Baseline | Gemma-4-31B-it CoT + RAG | 19 | 166 | 157 | 0.74 | 1 | False |
| Image | Energy | Qwen3.8-27B Baseline | Gemma-4-31B-it Baseline | 20 | 221 | 172 | 0.102 | 0.613 | False |
| Image | Energy | Qwen3.8-27B CoT | Gemma-4-31B-it CoT | 20 | 251 | 168 | 0.00791 | 0.0712 | False |
| Image | Energy | Qwen3.8-27B CoT + RAG | Gemma-4-31B-it CoT + RAG | 19 | 187 | 157 | 0.145 | 0.723 | False |
| Image | Carbs | Qwen3.8-27B Baseline | Qwen3.8-27B CoT | 20 | 22.2 | 22.1 | 0.776 | 1 | False |
| Image | Carbs | Qwen3.8-27B CoT | Qwen3.8-27B CoT + RAG | 20 | 22.1 | 20.9 | 0.898 | 1 | False |
| Image | Carbs | Qwen3.8-27B Baseline | Qwen3.8-27B CoT + RAG | 20 | 22.2 | 20.9 | 0.985 | 1 | False |
| Image | Carbs | Gemma-4-31B-it Baseline | Gemma-4-31B-it CoT | 20 | 18.6 | 17.3 | 0.506 | 1 | False |
| Image | Carbs | Gemma-4-31B-it CoT | Gemma-4-31B-it CoT + RAG | 19 | 18.1 | 21.4 | 0.00936 | 0.0843 | False |
| Image | Carbs | Gemma-4-31B-it Baseline | Gemma-4-31B-it CoT + RAG | 19 | 19.5 | 21.4 | 0.206 | 1 | False |
| Image | Carbs | Qwen3.8-27B Baseline | Gemma-4-31B-it Baseline | 20 | 22.2 | 18.6 | 0.601 | 1 | False |
| Image | Carbs | Qwen3.8-27B CoT | Gemma-4-31B-it CoT | 20 | 22.1 | 17.3 | 0.314 | 1 | False |
| Image | Carbs | Qwen3.8-27B CoT + RAG | Gemma-4-31B-it CoT + RAG | 19 | 21.7 | 21.4 | 0.615 | 1 | False |
| Text | Energy | Qwen3.8-27B Baseline | Qwen3.8-27B CoT | 50 | 117 | 134 | 0.16 | 0.479 | False |
| Text | Energy | Qwen3.8-27B CoT | Qwen3.8-27B CoT + RAG | 50 | 134 | 70.3 | 0.00954 | 0.0573 | False |
| Text | Energy | Qwen3.8-27B Baseline | Qwen3.8-27B CoT + RAG | 50 | 117 | 70.3 | 0.045 | 0.225 | False |
| Text | Energy | Gemma-4-31B-it Baseline | Gemma-4-31B-it CoT | 50 | 95.5 | 96.8 | 0.743 | 1 | False |
| Text | Energy | Gemma-4-31B-it CoT | Gemma-4-31B-it CoT + RAG | 48 | 96 | 19.1 | 7.68e-08 | 6.91e-07 | True |
| Text | Energy | Gemma-4-31B-it Baseline | Gemma-4-31B-it CoT + RAG | 48 | 96.7 | 19.1 | 3.54e-07 | 2.47e-06 | True |
| Text | Energy | Qwen3.8-27B Baseline | Gemma-4-31B-it Baseline | 50 | 117 | 95.5 | 0.508 | 1 | False |
| Text | Energy | Qwen3.8-27B CoT | Gemma-4-31B-it CoT | 50 | 134 | 96.8 | 0.0806 | 0.322 | False |
| Text | Energy | Qwen3.8-27B CoT + RAG | Gemma-4-31B-it CoT + RAG | 48 | 70.4 | 19.1 | 2.05e-07 | 1.64e-06 | True |
| Text | Carbs | Qwen3.8-27B Baseline | Qwen3.8-27B CoT | 50 | 11.7 | 12.4 | 0.459 | 0.459 | False |
| Text | Carbs | Qwen3.8-27B CoT | Qwen3.8-27B CoT + RAG | 50 | 12.4 | 7.79 | 0.0029 | 0.0174 | True |
| Text | Carbs | Qwen3.8-27B Baseline | Qwen3.8-27B CoT + RAG | 50 | 11.7 | 7.79 | 0.0461 | 0.231 | False |
| Text | Carbs | Gemma-4-31B-it Baseline | Gemma-4-31B-it CoT | 50 | 9.67 | 10.9 | 0.15 | 0.45 | False |
| Text | Carbs | Gemma-4-31B-it CoT | Gemma-4-31B-it CoT + RAG | 48 | 11 | 2.38 | 2.05e-07 | 1.84e-06 | True |
| Text | Carbs | Gemma-4-31B-it Baseline | Gemma-4-31B-it CoT + RAG | 48 | 9.66 | 2.38 | 5.73e-07 | 4.58e-06 | True |
| Text | Carbs | Qwen3.8-27B Baseline | Gemma-4-31B-it Baseline | 50 | 11.7 | 9.67 | 0.167 | 0.45 | False |
| Text | Carbs | Qwen3.8-27B CoT | Gemma-4-31B-it CoT | 50 | 12.4 | 10.9 | 0.0997 | 0.399 | False |
| Text | Carbs | Qwen3.8-27B CoT + RAG | Gemma-4-31B-it CoT + RAG | 48 | 7.76 | 2.38 | 2.06e-06 | 1.44e-05 | True |


Recognition: paired bootstrap of the F1 difference (meals resampled).

| task | arm_a | arm_b | F1_a | F1_b | F1_diff_b_minus_a | ci_low | ci_high | ci_excludes_0 |
|---|---|---|---|---|---|---|---|---|
| Open set | Gemma-4-31B-it Baseline | Gemma-4-31B-it CoT | 0.568 | 0.636 | 0.068 | -0.028 | 0.190 | False |
| Open set | Gemma-4-31B-it Baseline | Qwen3.8-27B Baseline | 0.568 | 0.522 | -0.046 | -0.177 | 0.077 | False |
| Open set | Gemma-4-31B-it Baseline | Qwen3.8-27B CoT | 0.568 | 0.705 | 0.136 | -0.021 | 0.300 | False |
| Open set | Gemma-4-31B-it CoT | Qwen3.8-27B Baseline | 0.636 | 0.522 | -0.115 | -0.265 | 0.032 | False |
| Open set | Gemma-4-31B-it CoT | Qwen3.8-27B CoT | 0.636 | 0.705 | 0.068 | -0.023 | 0.171 | False |
| Open set | Qwen3.8-27B Baseline | Qwen3.8-27B CoT | 0.522 | 0.705 | 0.183 | 0.007 | 0.358 | True |
| Closed set | Gemma-4-31B-it Baseline | Gemma-4-31B-it CoT | 0.857 | 0.886 | 0.029 | 0.000 | 0.080 | False |
| Closed set | Gemma-4-31B-it Baseline | Qwen3.8-27B Baseline | 0.857 | 0.818 | -0.039 | -0.133 | 0.064 | False |
| Closed set | Gemma-4-31B-it Baseline | Qwen3.8-27B CoT | 0.857 | 0.841 | -0.016 | -0.104 | 0.076 | False |
| Closed set | Gemma-4-31B-it CoT | Qwen3.8-27B Baseline | 0.886 | 0.818 | -0.068 | -0.167 | 0.024 | False |
| Closed set | Gemma-4-31B-it CoT | Qwen3.8-27B CoT | 0.886 | 0.841 | -0.045 | -0.136 | 0.044 | False |
| Closed set | Qwen3.8-27B Baseline | Qwen3.8-27B CoT | 0.818 | 0.841 | 0.023 | -0.051 | 0.100 | False |


## How reliable are these numbers?
* **Sample size.** 20 images and 50 questions: the 95 % CIs are wide (see fig03–fig05). Differences whose CIs overlap strongly should be reported as trends, not findings.
* **Determinism.** Greedy decoding: re-running gives the same answers, so run-to-run variance is 0; the uncertainty comes from the small, specific set of meals.
* **Agreement.** Bland–Altman bias / limits of agreement (fig07) and Lin's CCC (fig06) show whether a low MAE hides systematic over- or underestimation.
* **MAPE** is unstable for small references (e.g. fat in fruit meals) – compare medians and MAE too.
* **Open-set recognition** depends on the human review; Qwen and Gemma must be judged with the same rules (Richtig / Zu_allgemein in vergleich.csv).
* **Text task with RAG** uses the same USDA table as the reference values, so it measures lookup + arithmetic more than nutrition knowledge.
