# silhouette_score@one: accepted

- Run: `20261103-172358_P0` (e5, trial 2)
- Prompt setting: P0 (strict pruned bundle), 48125 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 21059 | 3607 | 0.1774 | 30.9 |

## Holdout: 6/6 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok

Bit-exact (test and holdout, no tolerance): 8/12

## Outside the supported range: 0 correct, 3 rejected, 0 wrong, 0 crashed (of 3)

- outside/000 (Python raised): rejected
- outside/001 (Python raised): rejected
- outside/002 (Python raised): rejected

Total: 1 attempts, $0.1774, 21059 input / 3607 output tokens, 30.9 s of model time.
