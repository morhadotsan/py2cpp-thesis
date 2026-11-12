# euclidean_distances: accepted

- Run: `20261103-133209_P` (e3, trial 1)
- Prompt setting: P (pruned bundle), 18522 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 8091 | 1976 | 0.0800 | 18.4 |

## Holdout: 6/6 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok

## Outside the supported range: 0 correct, 2 rejected, 0 wrong, 0 crashed (of 2)

- outside/000 (Python raised): rejected
- outside/001 (Python raised): rejected

Total: 1 attempts, $0.0800, 8091 input / 1976 output tokens, 18.4 s of model time.
