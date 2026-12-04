<!--
CoT ABLATION PROMPTS – edit freely, no code changes needed.
Read by group_common.load_cot_strategies(); used by run_group_experiments.py for the conditions
cot_zero_shot, cot_few_shot, cot_structured and cot_least_to_most.

How this file is read
* "# answer_format" holds the final-answer instruction, one "## recognition" and one "## nutrition" block.
  The answer parser looks for the LAST line starting with "FINAL ANSWER:" – keep that marker if you edit it.
* "# strategy: <name>" starts one strategy. <name> must stay one of: zero_shot, few_shot, structured,
  least_to_most (they map to the result folders cot_<name>).
* Inside a strategy, "## <section>" is the prompt for one sub-task:
      recognition_open, recognition_closed, nutrition_image, nutrition_text
  "## recognition" (both recognition tasks) and "## nutrition" (both nutrition tasks) work as fallbacks.
* Multi-turn strategies: "## <section> / stage 1", "## <section> / stage 2", ... Each stage is one user turn; the
  model answers every stage, and only the answer of the LAST stage is parsed. The image (if any) is attached to
  stage 1.
* Placeholders:
      {task}           the task description (image labels / question / allowed categories). If a section has no
                       {task}, the task is placed after the section text. Later stages normally omit it (the task
                       is already in the conversation) – stages after stage 1 never get it added automatically.
      {answer_format}  the matching "# answer_format" block. If the LAST stage has no {answer_format}, it is
                       appended at the end. Earlier stages never get it automatically.
* HTML comments (like this one) are ignored. Leading/trailing blank lines of each section are stripped.
* Changing this file changes the prompts: delete (or --redo) the matching result folders before re-running,
  otherwise existing answers are kept. Each run stores the SHA-256 of this file in _details/run_config.json.
-->

# answer_format

## recognition
First write out your reasoning. Then end your response with one line that starts with FINAL ANSWER: followed by a single JSON object with this structure: {"foods": ["food name", "food name"]}. Write nothing after the JSON object.

## nutrition
First write out your reasoning. Then end your response with one line that starts with FINAL ANSWER: followed by a single JSON object with exactly these numeric fields: energy_kcal, carbohydrates_g, protein_g, fat_g. Use kilocalories for energy and grams for carbohydrates, protein and fat, and write plain numbers without units. Write nothing after the JSON object.


# strategy: zero_shot
<!-- Kojima et al. (2022): no reasoning steps given, only the trigger sentence "Let's think step by step." placed
     at the very end, where the answer would start. -->

## recognition
{task}

{answer_format}

Let's think step by step.

## nutrition
{task}

{answer_format}

Let's think step by step.


# strategy: few_shot
<!-- Wei et al. (2022): worked examples (input -> reasoning -> answer) before the real task. No example photos
     are attached (that would use test images or need extra images); the example scenes are described in words.
     None of the example foods is a test meal. Nutrient values of the examples are the USDA FNDDS entries in
     data/fdc_index.csv (per 100 g): salmon baked 274 kcal / 0.01 C / 25.4 P / 18.4 F (2706286); potato baked,
     peel eaten 93 / 21.05 / 2.49 / 0.13 (2709524); broccoli raw 39 / 6.27 / 2.57 / 0.34 (2709643); oatmeal made
     with water 64 / 11.36 / 2.21 / 1.09 (2708381); blueberries raw 64 / 14.57 / 0.70 / 0.31 (2709275); coffee
     brewed 1 / 0 / 0.12 / 0.02 (2710375); bagel 264 / 52.38 / 10.56 / 1.32 (2707684); cream cheese regular
     343 / 4.56 / 5.79 / 33.49 (2705760); orange juice 100 % 47 / 10.17 / 0.77 / 0.34 (2709186). -->

## recognition_open
Below are worked examples that show how to reason from a meal image to the list of foods. The example images are described in words because no example photographs are attached.

Example 1
Image: a white dinner plate with a pink-orange fish fillet with thin white lines and a lightly browned top, half a potato with brown skin and a fluffy white inside, and several dark green, tree-shaped florets.
Reasoning: There are three separate components. The pink-orange flesh with white fat lines and flaky texture is salmon; the browned top suggests it was baked. The halved potato with intact skin and dry, fluffy interior is a baked potato, not mashed or fried. The green tree-shaped florets are broccoli. Nothing is hidden inside another food.
FINAL ANSWER: {"foods": ["Baked salmon", "Baked potato", "Broccoli"]}

Example 2
Image: a burrito cut in half on a board, showing rice, beans and minced meat inside a flour tortilla, next to a small bowl of chunky red salsa.
Reasoning: The rice, beans and meat are inside the tortilla, so they are part of one dish, the burrito, and are not listed separately. The small bowl holds a separate food: a chunky red sauce with visible tomato and onion pieces, which is salsa.
FINAL ANSWER: {"foods": ["Burrito", "Salsa"]}

Now solve the following task in the same way.

{task}

{answer_format}

## recognition_closed
Below are worked examples that show how to reason from a meal image to the allowed food categories. The example images are described in words because no example photographs are attached, and each example has its own example category list.

Example 1
Allowed food categories (example only): ["Baked potato", "Broccoli", "Carrots", "French fries", "Salmon", "Steak"]
Image: a white dinner plate with a pink-orange fish fillet with thin white lines and a lightly browned top, half a potato with brown skin and a fluffy white inside, and several dark green, tree-shaped florets.
Reasoning: There are three separate components. The pink-orange flaky fillet is fish, and of the allowed categories it matches "Salmon" (not "Steak", which would be dark red-brown meat). The halved potato with skin and fluffy inside is "Baked potato", not "French fries" (no sticks, no fried surface). The green tree-shaped florets are "Broccoli". "Carrots" are not visible.
FINAL ANSWER: {"foods": ["Salmon", "Baked potato", "Broccoli"]}

Example 2
Allowed food categories (example only): ["Burrito", "Rice", "Beans", "Salsa", "Taco"]
Image: a burrito cut in half on a board, showing rice, beans and minced meat inside a flour tortilla, next to a small bowl of chunky red salsa.
Reasoning: The rice and beans are inside the tortilla, so they belong to the "Burrito" and are not selected as separate categories. The food is rolled and closed, so it is a "Burrito", not an open "Taco". The small bowl of chunky red sauce is "Salsa".
FINAL ANSWER: {"foods": ["Burrito", "Salsa"]}

Now solve the following task in the same way, using only the allowed categories of the task.

{task}

{answer_format}

## nutrition_image
Below are worked examples that show how to reason from a meal image to the energy and macronutrient totals. The example images are described in words because no example photographs are attached.

Example 1
Correct food labels: ["Baked salmon", "Baked potato", "Broccoli"]
Image: a 26 cm dinner plate with a salmon fillet about 12 x 6 x 2.5 cm, half a medium potato with skin, and five broccoli florets.
Reasoning: The salmon fillet is about 12 x 6 x 2.5 cm = 180 cm3; with its tapered edges about 150 g. A whole medium potato is about 200 g; it is cut in half but both halves are on the plate, so 200 g. Five medium florets are about 80 g of broccoli. USDA values per 100 g: salmon, baked 274 kcal, 0 g carbohydrates, 25.4 g protein, 18.4 g fat; potato, baked, peel eaten 93 kcal, 21.1 g carbohydrates, 2.5 g protein, 0.1 g fat; broccoli 39 kcal, 6.3 g carbohydrates, 2.6 g protein, 0.3 g fat. Salmon 150 g: 411 kcal, 0 g C, 38.1 g P, 27.6 g F. Potato 200 g: 186 kcal, 42.1 g C, 5.0 g P, 0.3 g F. Broccoli 80 g: 31 kcal, 5.0 g C, 2.1 g P, 0.3 g F. Totals: 628 kcal, 47.1 g C, 45.2 g P, 28.2 g F. Check: 4 x 47.1 + 4 x 45.2 + 9 x 28.2 = 623 kcal, close to 628.
FINAL ANSWER: {"energy_kcal": 628, "carbohydrates_g": 47.1, "protein_g": 45.2, "fat_g": 28.2}

Example 2
Correct food labels: ["Oatmeal", "Blueberries", "Coffee"]
Image: a cereal bowl (about 15 cm wide) filled to just below the rim with porridge, a small handful of blueberries on top, and a mug of black coffee.
Reasoning: A cereal bowl filled this way holds about one cup of cooked oatmeal, about 250 g. A small handful of blueberries is about 50 g. A standard mug holds about 240 g of coffee. USDA values per 100 g: oatmeal made with water 64 kcal, 11.4 g carbohydrates, 2.2 g protein, 1.1 g fat; blueberries 64 kcal, 14.6 g carbohydrates, 0.7 g protein, 0.3 g fat; brewed coffee 1 kcal, 0 g carbohydrates, 0.1 g protein, 0 g fat. Oatmeal 250 g: 160 kcal, 28.4 g C, 5.5 g P, 2.7 g F. Blueberries 50 g: 32 kcal, 7.3 g C, 0.4 g P, 0.2 g F. Coffee 240 g: 2 kcal, 0 g C, 0.3 g P, 0 g F. Totals: 194 kcal, 35.7 g C, 6.2 g P, 2.9 g F. Check: 4 x 35.7 + 4 x 6.2 + 9 x 2.9 = 194 kcal.
FINAL ANSWER: {"energy_kcal": 194, "carbohydrates_g": 35.7, "protein_g": 6.2, "fat_g": 2.9}

Now solve the following task in the same way.

{task}

{answer_format}

## nutrition_text
Below are worked examples that show how to reason from a meal description to the energy and macronutrient totals.

Example 1
Meal description: For lunch I'm having 150g Fish, salmon, baked or broiled, 200g Potato, baked, peel eaten, and 80g Broccoli, raw.
Reasoning: The amounts are given: 150 g salmon, 200 g potato, 80 g broccoli. USDA values per 100 g: salmon, baked or broiled 274 kcal, 0 g carbohydrates, 25.4 g protein, 18.4 g fat; potato, baked, peel eaten 93 kcal, 21.1 g carbohydrates, 2.5 g protein, 0.1 g fat; broccoli, raw 39 kcal, 6.3 g carbohydrates, 2.6 g protein, 0.3 g fat. Salmon: 411 kcal, 0 g C, 38.1 g P, 27.6 g F. Potato: 186 kcal, 42.1 g C, 5.0 g P, 0.3 g F. Broccoli: 31 kcal, 5.0 g C, 2.1 g P, 0.3 g F. Totals: 628 kcal, 47.1 g C, 45.2 g P, 28.2 g F. Check: 4 x 47.1 + 4 x 45.2 + 9 x 28.2 = 623 kcal, close to 628.
FINAL ANSWER: {"energy_kcal": 628, "carbohydrates_g": 47.1, "protein_g": 45.2, "fat_g": 28.2}

Example 2
Meal description: Breakfast is 90g Bagel with 30g Cream cheese, regular, plain and 250g Orange juice, 100%, NFS.
Reasoning: The amounts are given: 90 g bagel, 30 g cream cheese, 250 g orange juice. USDA values per 100 g: bagel 264 kcal, 52.4 g carbohydrates, 10.6 g protein, 1.3 g fat; cream cheese, regular 343 kcal, 4.6 g carbohydrates, 5.8 g protein, 33.5 g fat; orange juice 47 kcal, 10.2 g carbohydrates, 0.8 g protein, 0.3 g fat. Bagel: 238 kcal, 47.1 g C, 9.5 g P, 1.2 g F. Cream cheese: 103 kcal, 1.4 g C, 1.7 g P, 10.0 g F. Orange juice: 118 kcal, 25.4 g C, 1.9 g P, 0.9 g F. Totals: 459 kcal, 73.9 g C, 13.1 g P, 12.1 g F. Check: 4 x 73.9 + 4 x 13.1 + 9 x 12.1 = 457 kcal.
FINAL ANSWER: {"energy_kcal": 459, "carbohydrates_g": 73.9, "protein_g": 13.1, "fat_g": 12.1}

Now solve the following task in the same way.

{task}

{answer_format}


# strategy: structured
<!-- Task-specific CoT (Khlaisamniang et al. 2025; Bhatambarekar & Sarkar 2026): explicit food-analysis steps
     (identification -> portion estimation -> nutrient estimation -> checks). Same steps as data/CoT.md (the
     "agreed CoT v1" of the cot condition), but here the model is asked to WRITE the steps out before the final
     JSON. In the cot (v1) condition the prompt demanded JSON only, so the steps were never written. -->

## recognition
Work through the following steps in order and write out each step.

Step 1: List every visually separate component on the plate and count them.
Step 2: For each component describe the following:
- Colour
- Surface texture
- Shape / cut
- Cooking method (e.g. fried, grilled, mashed, covered with sauce or glazing)
- if visible: interior
Step 3: For each component give the 2 most likely candidates and the visual cue that separates them (e.g. meat fibre colour, grain, smooth vs breaded surface, sauce colour / consistency).
Step 4: Pick one candidate. Do not list ingredients that are part of another food (e.g. rice inside sushi, buns inside burger) as separate items.

{task}

{answer_format}

## nutrition_image
Work through the following steps in order and write out each step.

Step 1 – Itemise: list each food (the given labels).
Step 2 – Quantity: use reference objects (dinner plate ≈ 26 cm, fork ≈ 19 cm, cup) to estimate each item's dimensions → volume (ml) → weight (g) using a typical density. Judge each item independently; small sides can be only 10–30 g.
Step 3 – Per-100 g values: for each item state kcal, carbs, protein, fat per 100 g for the matching USDA FoodData Central entry (prepared form, e.g. "fried", "with gravy", "cooked").
Step 4 – Compute: value = per-100 g × grams / 100, per item and nutrient.
Step 5 – Sum the items.
Step 6 – Sanity checks:
- Energy ≈ 4·carbs + 4·protein + 9·fat (+ 7·alcohol g for wine/beer/sangria); if off by >15 %, recheck Step 3.
- Fruit, vegetables, plain rice/pasta, water and lean fish have ~0–2 g fat/100 g; fried food, pastry, cheese and nut butters are high-fat.

{task}

{answer_format}

## nutrition_text
Work through the following steps in order and write out each step.

Step 1 – Itemise: list each food named in the question.
Step 2 – Quantity: take the gram amount stated for each item exactly.
Step 3 – Per-100 g values: for each item state kcal, carbs, protein, fat per 100 g for the matching USDA FoodData Central entry (prepared form, e.g. "fried", "with gravy", "cooked").
Step 4 – Compute: value = per-100 g × grams / 100, per item and nutrient.
Step 5 – Sum the items.
Step 6 – Sanity checks:
- Energy ≈ 4·carbs + 4·protein + 9·fat (+ 7·alcohol g for wine/beer/sangria); if off by >15 %, recheck Step 3.
- Fruit, vegetables, plain rice/pasta, water and lean fish have ~0–2 g fat/100 g; fried food, pastry, cheese and nut butters are high-fat.
- Water / plain carbonated water = 0 kcal.

{task}

{answer_format}


# strategy: least_to_most
<!-- Zhou et al. (2022): stage 1 = problem decomposition (the model lists simpler subquestions), stage 2 =
     sequential subproblem solving (each answer is used for the next subquestion), as two turns of one
     conversation. Zero-shot version (no decomposition exemplars), so that the effect of decomposition is not
     mixed with the effect of examples; add exemplars here if you want the original few-shot variant. -->

## recognition / stage 1
{task}

Do not answer yet. First break this problem down into simpler subquestions that have to be answered to solve it. Order them from the simplest to the hardest, so that the answer to each one helps with the next. The last subquestion must be the original problem. Only write the numbered list of subquestions.

## recognition / stage 2
Now solve the subquestions one by one, in the order you listed them. Write each one as "Q<number>: ..." followed by its answer "A<number>: ...", and use the answers to the earlier subquestions when solving the later ones. The answer to the last subquestion is the solution of the original problem.

{answer_format}

## nutrition / stage 1
{task}

Do not answer yet. First break this problem down into simpler subquestions that have to be answered to solve it. Order them from the simplest to the hardest, so that the answer to each one helps with the next. The last subquestion must be the original problem. Only write the numbered list of subquestions.

## nutrition / stage 2
Now solve the subquestions one by one, in the order you listed them. Write each one as "Q<number>: ..." followed by its answer "A<number>: ...", and use the answers to the earlier subquestions when solving the later ones. The answer to the last subquestion is the solution of the original problem.

{answer_format}
