# kmeans_predict: accepted

- Run: `20261112-151647_F` (e7, trial 3)
- Prompt setting: F (fast: accepted program optimised with OpenBLAS), 5454 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 2270 | 3819 | 0.0877 | 30.1 |

## Holdout: 7/7 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok
- holdout/006: ok

Bit-exact (test and holdout, no tolerance): 13/13

## Outside the supported range: 0 correct, 5 rejected, 0 wrong, 0 crashed (of 5)

- outside/000 (Python raised): rejected
- outside/001 (Python raised): rejected
- outside/002 (Python raised): rejected
- outside/003 (Python raised): rejected
- outside/004 (Python raised): rejected

Total: 1 attempts, $0.0877, 2270 input / 3819 output tokens, 30.1 s of model time.
