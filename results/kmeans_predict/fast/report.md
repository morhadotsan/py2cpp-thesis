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

## Negative tests (outside the supported range): 5/5 passed (0 correct, 5 rejected, 0 wrong, 0 crashed)

- outside/000 (Python raised): rejected, passed
- outside/001 (Python raised): rejected, passed
- outside/002 (Python raised): rejected, passed
- outside/003 (Python raised): rejected, passed
- outside/004 (Python raised): rejected, passed
