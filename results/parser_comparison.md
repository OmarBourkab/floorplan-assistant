# Parser comparison

Exact match (all of: bedrooms, bathrooms, balconies, storage, area ±2 %, entrance, storeys, open plan).

| Parser | test_in | test_heldout | free_form | free_form_st | mean latency |
|---|---|---|---|---|---|
| rule-based parser | 100.0 % | 16.5 % | 100.0 % | 83.3 % | 0 ms |
| Qwen2.5-0.5B-Instruct off the shelf (few-shot) | 26.5 % | 24.0 % | 16.7 % | 33.3 % | 3517 ms |
| Qwen2.5-0.5B-Instruct fine-tuned (LoRA) | 100.0 % | 59.5 % | 91.7 % | 83.3 % | 2254 ms |

Per-field accuracy on test_heldout (unseen wordings):

| Parser | bedroom | bathroom | balcony | storage | area | entrance | storeys | open_plan |
|---|---|---|---|---|---|---|---|---|
| rule-based parser | 64 | 77 | 80 | 90 | 76 | 100 | 100 | 48 |
| Qwen2.5-0.5B-Instruct off the shelf (few-shot) | 92 | 85 | 55 | 86 | 99 | 86 | 88 | 96 |
| Qwen2.5-0.5B-Instruct fine-tuned (LoRA) | 98 | 100 | 82 | 94 | 100 | 100 | 98 | 80 |
