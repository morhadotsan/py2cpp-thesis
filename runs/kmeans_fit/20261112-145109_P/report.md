# kmeans_fit: accepted

- Run: `20261112-145109_P` (e6, trial 2)
- Prompt setting: P (pruned bundle), 84371 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 34071 | 13950 | 0.4494 | 121.3 |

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

## Outside the supported range: 0 correct, 9 rejected, 0 wrong, 0 crashed (of 9)

- outside/000 (Python raised): rejected
- outside/001 (Python raised): rejected
- outside/002 (Python raised): rejected
- outside/003 (Python raised): rejected
- outside/004 (Python raised): rejected
- outside/005 (Python raised): rejected
- outside/006 (Python raised): rejected
- outside/007 (Python raised): rejected
- outside/008 (Python raised): rejected

Total: 1 attempts, $0.4494, 34071 input / 13950 output tokens, 121.3 s of model time.
