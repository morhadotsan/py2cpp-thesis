# standard_scaler: accepted

- Run: `20261112-144323_P` (e6, trial 1)
- Prompt setting: P (pruned bundle), 47398 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 19168 | 4671 | 0.1893 | 41.1 |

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

Total: 1 attempts, $0.1893, 19168 input / 4671 output tokens, 41.1 s of model time.
