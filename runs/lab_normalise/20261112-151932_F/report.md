# lab_normalise: accepted

- Run: `20261112-151932_F` (e7, trial 3)
- Prompt setting: F (fast: accepted program optimised with OpenBLAS), 5632 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 2454 | 5200 | 0.1163 | 43.8 |

## Holdout: 7/7 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok
- holdout/006: ok

Bit-exact (test and holdout, no tolerance): 12/13

## Outside the supported range: 0 correct, 7 rejected, 0 wrong, 0 crashed (of 7)

- outside/000 (Python raised): rejected
- outside/001 (Python raised): rejected
- outside/002 (Python raised): rejected
- outside/003 (Python raised): rejected
- outside/004 (Python raised): rejected
- outside/005 (Python raised): rejected
- outside/006 (Python raised): rejected

Total: 1 attempts, $0.1163, 2454 input / 5200 output tokens, 43.8 s of model time.
