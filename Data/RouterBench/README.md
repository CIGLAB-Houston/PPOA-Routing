# RouterBench evaluation data

[RouterBench](https://huggingface.co/datasets/withmartian/routerbench) provides evaluation outcomes for requests routed to different language models. See the [RouterBench paper](https://arxiv.org/abs/2403.12031) for the original benchmark.

The file `routing.npz` contains three numerical arrays extracted from the prepared experiment cache. It omits prompts, model responses, and unrelated budget settings. The evaluation starts from these arrays and requires no model calls or training.

| Array | Shape | Values |
|---|---:|---|
| `rewards` | 47,996 × 11 | Scaled request rewards |
| `energy` | 47,996 × 11 | Estimated consumption in kWh |
| `offline_rewards` | 440 | Offline reward per episode at 10 kWh |

## Construction

The original data builder retained requests with at least one correct model response and repeated the ordered data four times. It estimated energy from input length, a 512-token output cap, and model-specific coefficients. It rescaled energy to a global maximum of 0.1 kWh, then removed any row with a model above 0.01 kWh. The resulting data contains four copies of 11,999 rows.

The reward for each model is its correctness score minus 100 times its cost. The builder scaled these rewards to [0, 1] using the minimum and maximum over all retained entries.

The columns in both matrices follow the same order.

| Column (zero-based) | Model |
|---:|---|
| 0 | WizardLM/WizardLM-13B-V1.2 |
| 1 | claude-instant-v1 |
| 2 | claude-v1 |
| 3 | claude-v2 |
| 4 | gpt-3.5-turbo-1106 |
| 5 | gpt-4-1106-preview |
| 6 | meta/code-llama-instruct-34b-chat |
| 7 | meta/llama-2-70b-chat |
| 8 | mistralai/mistral-7b-chat |
| 9 | mistralai/mixtral-8x7b-chat |
| 10 | zero-one-ai/Yi-34B-Chat |

## Episodes and offline benchmark

Episode 1 starts at row 0. Each subsequent window starts 100 rows later and spans 4,000 rounds. The windows overlap and preserve dataset order. Both methods use the largest observed energy value as the consumption bound.

[The offline benchmark](../../Utils/offline.py) selects models using a scalar energy price and 40 bisection steps. It compares the best feasible reward with a repaired allocation that drops requests in ascending order of reward per kWh. This procedure approximates the offline optimum. The saved values use single precision.

## Randomness

DMD draws Gaussian noise in episode order from one NumPy RandomState per seed. FTRL initializes each tree with the seed plus the zero-based episode index. Fixed public seeds support reproducible simulations. A deployed privacy mechanism would need fresh randomness.
