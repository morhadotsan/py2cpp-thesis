# standard_scaler: accepted

- Run: `20261112-150712_F` (e7, trial 2)
- Prompt setting: F (fast: accepted program optimised with OpenBLAS), 6446 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 2850 | 5446 | 0.1232 | 46.4 |

## Holdout: 6/6 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok

Bit-exact (test and holdout, no tolerance): 12/12

## Outside the supported range: 1 correct, 6 rejected, 0 wrong, 0 crashed (of 7)

- outside/000 (Python output): correct
- outside/001 (Python raised): rejected
- outside/002 (Python raised): rejected
- outside/003 (Python raised): rejected
- outside/004 (Python raised): rejected
- outside/005 (Python raised): rejected
- outside/006 (Python raised): rejected

Total: 1 attempts, $0.1232, 2850 input / 5446 output tokens, 46.4 s of model time.
