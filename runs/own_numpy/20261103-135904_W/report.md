# own_numpy: accepted

- Run: `20261103-135904_W` (e3, trial 3)
- Prompt setting: W (whole executed functions), 13411 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 6085 | 2207 | 0.0746 | 18.4 |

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

Total: 1 attempts, $0.0746, 6085 input / 2207 output tokens, 18.4 s of model time.
