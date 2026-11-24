# silhouette_score: accepted

- Run: `20261112-151722_F` (e7, trial 3)
- Prompt setting: F (fast: accepted program optimised with OpenBLAS), 7052 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 3189 | 5428 | 0.1245 | 44.6 |

## Holdout: 6/6 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok

Bit-exact (test and holdout, no tolerance): 10/12

## Negative tests (outside the supported range): 7/7 passed (0 correct, 7 rejected, 0 wrong, 0 crashed)

- outside/000 (Python raised): rejected, passed
- outside/001 (Python raised): rejected, passed
- outside/002 (Python raised): rejected, passed
- outside/003 (Python raised): rejected, passed
- outside/004 (Python raised): rejected, passed
- outside/005 (Python raised): rejected, passed
- outside/006 (Python raised): rejected, passed
