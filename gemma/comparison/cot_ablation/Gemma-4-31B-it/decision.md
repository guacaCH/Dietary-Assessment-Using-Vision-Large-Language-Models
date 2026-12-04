# Decision: which CoT strategy to use (Gemma-4-31B-it)

**Decision: use Few-shot CoT** as the CoT arm, and as the base for the CoT + RAG stage.

Source: `summary.md` and `tables/` in this folder (20 images, 50 text questions, 95 % bootstrap CIs, Wilcoxon + Holm).

## Why

| | Zero-shot | **Few-shot** | Structured | Least-to-most |
|---|---|---|---|---|
| Open recognition F1 (baseline 0.568) | 0.545 | **0.659** ✱ | 0.591 | 0.591 |
| Closed recognition F1 (baseline 0.857) | 0.874 | 0.874 | **0.886** | 0.876 |
| Image nutrition, mean MAE change | −13.4 % | **−19.7 %** | +5.6 % | −18.7 % |
| Text nutrition, mean MAE change | −28.8 % | −31.6 % | **−32.3 %** | −26.0 % |
| Nutrition overall (8 cells) | −21.1 % | **−25.6 %** | −13.4 % | −22.3 % |
| Median tokens, image / text nutrition | 392 / 522 | 574 / 466 | 792 / 682 | 1044 / 954 |

✱ = the only recognition gain over the baseline whose CI excludes 0.

1. **It is the only strategy that is best or close to best on every sub-task.** It ranks first for open recognition, image nutrition and nutrition overall. For closed recognition (−0.012 F1) and text nutrition (−0.7 pp) it is very close to the winner, and those gaps are much smaller than the CIs.
2. **It gives the only significant recognition improvement:** open-set F1 +0.091 [+0.022, +0.171] over the baseline.
3. **It has no weak sub-task.** Structured CoT wins text nutrition but is *worse* than the baseline on image nutrition (+5.6 % MAE; energy, carbs and protein all go up). Zero-shot CoT is slightly worse than the baseline on open recognition.
4. **It costs less than the multi-step strategies.** It uses about half the tokens and time of Least-to-most (2 turns) and less than Structured CoT. Least-to-most has the lowest image MAPE but no significant edge, so it is not worth the cost.
5. **It is reliable.** All four strategies produced 100 % valid, strictly formatted answers with no truncation, so this does not separate them.

## Caveats

- On image nutrition (n = 20), none of the CoT strategies is significantly better than the baseline after Holm correction. The image ranking is a tendency, not proof.
- On text nutrition, all four strategies significantly reduce Energy and Fat MAE, and they do not differ meaningfully from each other. The main finding there is that CoT helps, more than which CoT you pick.
- Image fat MAPE stays high for Few-shot (114.8 %), because a few low-fat meals produce large percentage errors. Least-to-most handles this better (55.9 %). Mention it in the error analysis.
