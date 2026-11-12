# kmeans_predict: accepted

- Run: `20261103-133259_W` (e3, trial 1)
- Prompt setting: W (whole executed functions), 45915 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 18655 | 1807 | 0.1294 | 16.6 |

## Holdout: 7/7 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok
- holdout/006: ok

## Outside the supported range: 0 correct, 2 rejected, 0 wrong, 0 crashed (of 2)

- outside/000 (Python raised): rejected
- outside/001 (Python raised): rejected

Total: 1 attempts, $0.1294, 18655 input / 1807 output tokens, 16.6 s of model time.
