# kmeans_fit: accepted

- Run: `20261112-151813_F` (e7, trial 3)
- Prompt setting: F (fast: accepted program optimised with OpenBLAS), 12307 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 5485 | 8747 | 0.2024 | 71.5 |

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

## Negative tests (outside the supported range): 9/9 passed (0 correct, 9 rejected, 0 wrong, 0 crashed)

- outside/000 (Python raised): rejected, passed
- outside/001 (Python raised): rejected, passed
- outside/002 (Python raised): rejected, passed
- outside/003 (Python raised): rejected, passed
- outside/004 (Python raised): rejected, passed
- outside/005 (Python raised): rejected, passed
- outside/006 (Python raised): rejected, passed
- outside/007 (Python raised): rejected, passed
- outside/008 (Python raised): rejected, passed
