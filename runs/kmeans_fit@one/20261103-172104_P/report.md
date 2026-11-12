# kmeans_fit@one: accepted

- Run: `20261103-172104_P` (e5, trial 2)
- Prompt setting: P (pruned bundle), 57172 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 23626 | 18827 | 0.4947 | 168.3 |

## Holdout: 8/8 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok
- holdout/006: ok
- holdout/007: ok

Bit-exact (test and holdout, no tolerance): 14/14

## Outside the supported range: 0 correct, 3 rejected, 0 wrong, 0 crashed (of 3)

- outside/000 (Python raised): rejected
- outside/001 (Python raised): rejected
- outside/002 (Python raised): rejected

Total: 1 attempts, $0.4947, 23626 input / 18827 output tokens, 168.3 s of model time.
