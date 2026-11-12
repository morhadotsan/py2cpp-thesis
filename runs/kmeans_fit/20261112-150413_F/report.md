# kmeans_fit: accepted

- Run: `20261112-150413_F` (e7, trial 1)
- Prompt setting: F (fast: accepted program optimised with OpenBLAS), 12307 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 5485 | 7815 | 0.1837 | 61.0 |

## Holdout: 8/8 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok
- holdout/006: ok
- holdout/007: ok

Bit-exact (test and holdout, no tolerance): 13/14

## Outside the supported range: 0 correct, 9 rejected, 0 wrong, 0 crashed (of 9)

- outside/000 (Python raised): rejected
- outside/001 (Python raised): rejected
- outside/002 (Python raised): rejected
- outside/003 (Python raised): rejected
- outside/004 (Python raised): rejected
- outside/005 (Python raised): rejected
- outside/006 (Python raised): rejected
- outside/007 (Python raised): rejected
- outside/008 (Python raised): rejected

Total: 1 attempts, $0.1837, 5485 input / 7815 output tokens, 61.0 s of model time.
