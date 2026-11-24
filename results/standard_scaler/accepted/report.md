# standard_scaler: accepted

- Run: `20261112-145413_P` (e6, trial 3)
- Prompt setting: P (pruned bundle), 47398 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 19168 | 3738 | 0.1706 | 32.2 |

## Holdout: 6/6 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok

Bit-exact (test and holdout, no tolerance): 12/12

## Negative tests (outside the supported range): 7/7 passed (1 correct, 6 rejected, 0 wrong, 0 crashed)

- outside/000 (Python output): correct, passed
- outside/001 (Python raised): rejected, passed
- outside/002 (Python raised): rejected, passed
- outside/003 (Python raised): rejected, passed
- outside/004 (Python raised): rejected, passed
- outside/005 (Python raised): rejected, passed
- outside/006 (Python raised): rejected, passed
