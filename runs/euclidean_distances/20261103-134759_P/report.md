# euclidean_distances: accepted

- Run: `20261103-134759_P` (e3, trial 2)
- Prompt setting: P (pruned bundle), 18522 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 8091 | 1606 | 0.0726 | 13.8 |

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

Total: 1 attempts, $0.0726, 8091 input / 1606 output tokens, 13.8 s of model time.
