# own_numpy: accepted

- Run: `20261103-134418_P` (e3, trial 2)
- Prompt setting: P (pruned bundle), 13817 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 6208 | 2573 | 0.0825 | 21.5 |

## Holdout: 6/6 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok

## Outside the supported range: 1 correct, 1 rejected, 0 wrong, 0 crashed (of 2)

- outside/000 (Python output): correct
- outside/001 (Python raised): rejected

Total: 1 attempts, $0.0825, 6208 input / 2573 output tokens, 21.5 s of model time.
