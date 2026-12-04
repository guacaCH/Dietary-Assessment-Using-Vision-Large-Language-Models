Chain of Thought
====

# Recognition CoT
Step 1: List every visually seperate component on the plate and count them.
Step 2: For each component describe the following:
- Colour
- Surface texture
- Shape / cut
- Cooking method (e.g. fried, grilled, mashed, covered with sauce or glacing)
- if visible: interior

Step 3: For each component give the 2 most likely candidates and the visual cue that separates them (e.g. mead fibre colour, grain, smooth vs breaded surface, sauce colour / consistency).

Step 4: Pick one candidate. Do not list ingredients that are part of another food (e.g. rice inside sushi, buns inside burger) as separate items.

# Nutrition CoT

Step 1 – Itemise: list each food (given labels / foods named in the question).

Step 2 – Quantity:
- Use reference objects (dinner plate ≈ 26 cm, fork ≈ 19 cm, cup)to estimate each item's dimensions → volume (ml) → weight (g) using a typical density. Judge each item independently; small sides can be only 10–30 g. (image)
- Take the gram amount stated for each item exactly. (text)

Step 3 – Per-100 g values: for each item state kcal, carbs, protein, fat per 100 g for the matching USDA FoodData entral entry (prepared form, e.g. "fried", "with gravy", "cooked").

Step 4 – Compute: value = per-100 g × grams / 100, per item and nutrient.

Step 5 – Sum the items.

Step 6 – Sanity checks:
- Energy ≈ 4·carbs + 4·protein + 9·fat (+ 7·alcohol g for wine/beer/sangria); if off by >15 %, recheck Step 3.
- Fruit, vegetables, plain rice/pasta, water and lean fish have ~0–2 g fat/100 g; fried food, pastry, cheese and nut butters are high-fat.
- Water / plain carbonated water = 0 kcal.