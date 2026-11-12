# standard_scaler: accepted

- Run: `20261027-094444_P` (dev)
- Prompt setting: P (pruned bundle), 20144 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 8342 | 1540 | 0.0725 | 13.2 |

## Holdout: 6/6 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok

Total: 1 attempts, $0.0725, 8342 input / 1540 output tokens, 13.2 s of model time.
