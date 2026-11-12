# lab_normalise: accepted

- Run: `20261104-132534_W` (e3, trial 1)
- Prompt setting: W (whole executed functions), 19781 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 8634 | 1911 | 0.0814 | 15.8 |

## Holdout: 7/7 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok
- holdout/006: ok

Bit-exact (test and holdout, no tolerance): 13/13

## Outside the supported range: 0 correct, 3 rejected, 0 wrong, 0 crashed (of 3)

- outside/000 (Python raised): rejected
- outside/001 (Python raised): rejected
- outside/002 (Python raised): rejected

Total: 1 attempts, $0.0814, 8634 input / 1911 output tokens, 15.8 s of model time.
