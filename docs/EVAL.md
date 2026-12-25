# Evaluation

## The golden dataset

[`eval/golden.toml`](../eval/golden.toml) has 43 questions, and 31 of them are the critical suite. Besides ordinary questions, they cover empty results, columns that are easy to confuse, personal data, requests to change data, hostile text in a file, and follow-ups.

Each expected answer comes from a reference query, not from a model. The answers are frozen in `eval/golden_expected.json` together with a fingerprint of all rows in the database. A run refuses to start on other data. After a deliberate change to the data or the questions:

```bash
uv run python -m eval.snapshot --write
```

## How an answer is scored

Code decides whether a case passes, never a model:

- **Correct answer:** the answer states every expected figure, and in a breakdown each figure on a line with its own name. Rounding is accepted up to 0.5%. Counts must be exact.
- **Tool accuracy:** the needed tools succeeded in the right order, and there were not too many calls.
- **Task completion:** both of these.

Four more numbers explain a failure or its price:

- **Correct data retrieved:** the expected values were in the tool results. If they were, but the answer is wrong, the agent misreported them.
- **Queries with invented names:** SQL queries that failed because a column or table does not exist.
- **Explanation, 1 to 5:** a model grades the text only. By default it is the same model that answers, so read it as a trend and not as a grade.
- **Tokens and cost,** at [list price](https://ai.google.dev/gemini-api/docs/pricing).

Latency is not reported: the runs are slowed down to stay within the rate limit.

A run that breaks off, for example at a rate limit, counts as unfinished, not as wrong.

## Running it

```bash
uv run python -m eval.run --judge                         # all questions
uv run python -m eval.run --case refunds-2025             # one question
uv run python -m eval.run --prompt system_v3 --langsmith  # another prompt, stored in LangSmith
uv run python -m eval.report A.json B.json                # compare saved runs
```

A question takes about 5 model calls. `--rpm` sets the pace: the free tier of Gemini allows 15 calls per minute, so all 43 questions take about 20 minutes. It also allows 500 calls per day, and one full run with `--judge` needs about 260. When the quota runs out, `--output FILE --resume` goes on later with what is missing.

`--langsmith` stores the dataset once per version, and each run as an experiment with its full traces. The dataset always holds all questions, so partial and resumed runs can be compared with full ones. The answer to the one question about approved personal data stays out of the dataset, and its trace has no content.

## The regression gate

CI checks every pull request in two ways:

1. **Without a model:** the reference queries run through the agent's real tools and must give the frozen answers. This catches code that blocks or distorts a correct query.
2. **With the real model:** the critical suite is compared with [`eval/baseline.json`](../eval/baseline.json). This catches changes to prompts.

Models vary, so a single failure does not block. A case counts as a regression if it always passed in the baseline and now fails most of three attempts. The safety cases marked `must_pass` may not fail even once.

A run that cannot finish, for example because the quota is used up, also fails the job: nothing was shown to be fine. Run the job again then.

The second check needs the repository secret `GOOGLE_API_KEY`. **Without it, the job only prints a warning,** which is also what happens for pull requests from forks. To make a new baseline after an improvement:

```bash
uv run python -m eval.run --judge --output eval/baseline.json
```

`--repeat 2` makes a steadier baseline, but needs more than a day's free quota. The critical suite takes about 150 calls, so the free tier covers about three pull request runs per day.

The current baseline is one full run of `system_v5`, plus three more attempts each at `conversion-by-device` and `top-products-chart`. The README shows the full run only.

## Results by prompt

One run each over the 43 questions, on 2026-12-25 with `gemini-3.5-flash-lite`:

| Metric | system_v4 | system_v5 |
|---|---|---|
| Task completion | 95.3% | 95.3% |
| Correct answer | 95.3% | 95.3% |
| Tool accuracy | 100.0% | 100.0% |
| Correct data retrieved | n/a | 92.1% |
| Queries with invented names | 0.0% | 0.0% |
| Explanation, judged (1-5) | 4.8 | 4.8 |
| Tokens per question | 13,040 | 13,490 |
| Cost per question | $0.0048 | $0.0049 |

The total is the same, but the misses differ:

- **`top-products-chart`:** `system_v4` took "last quarter" to be in 2024. `system_v5` had the right quarter in all four attempts.
- **`conversion-by-device`:** `system_v5` counted only completed orders in one of four attempts. The question asks for any order.
- **`regression-slope`:** wrong with both, and always the same value. The agent puts the filter on year and status into a `LEFT JOIN` to `orders`, but sums `order_items`, so nothing is filtered out. The answer looks normal, which makes this the most serious known fault.

The last two do not always pass, so the regression gate does not protect them.

## Known gaps

- `system_v5` was measured together with `intent_v3`, and `system_v4` with `intent_v2`. The comparison does not separate the two.
- `intent_v4` came after the run. It only tells the small model not to name a data source in the opening sentence, which the agent itself never sees.
- If a question fits both the database and an uploaded file, the agent should ask which one is meant. It mostly picks one instead. The live test `test_the_real_model_asks_which_source_is_meant` shows this, and no golden question covers it.
- *Correct data retrieved* is too low by one question: for `best-month`, the tool returned `2025-12` where the check looks for `December`.
- Only the `system_v5` run is in LangSmith. The numbers for `system_v4` come from its saved run.
