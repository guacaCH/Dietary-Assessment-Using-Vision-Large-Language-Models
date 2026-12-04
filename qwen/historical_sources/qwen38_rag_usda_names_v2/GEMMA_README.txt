Image CoT+RAG using USDA Entry description queries, version 2

20 image tasks only. Same 5431-entry fdc_index.csv. Search queries come from the
USDA Entry column of food_categories.csv, not the shorter Food labels. No weights
or target meal nutrient totals are shared. IDs in the category CSV are metadata,
not retrieval keys. Exact normalized descriptions rank first, then lexical
neighbors up to the unchanged budget of 3 candidates per food.

32 of 34 unique descriptions have an exact match. The two missing descriptions
use disclosed generic alternatives: nigari extra-firm tofu -> Soybean curd;
Thai coconut chicken curry -> Chicken curry. These do not establish identical
composition. The alternative limitation is included in the model prompt.
Pancakes, NFS resolves by name to 2708294, not the incorrect supplied popcorn ID.
Reference meal totals are unchanged, including the previous MEAL13 correction.

messages.json and contexts.json provide the exact frozen inputs. Confirm these
against Gemma's actual search/prompts before claiming identical experimental
conditions. This is a new retrieval variant, not a verified replica of Gemma.
Image V2 JSON instructions, minimal CoT, 256 tokens, native thinking off retained.
Text tasks are not affected or rerun. A human-reviewed nutrient calculation trace
cannot be inferred from final totals alone.
