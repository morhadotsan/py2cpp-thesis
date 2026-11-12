# euclidean_distances: accepted

- Run: `20261112-150213_F` (e7, trial 1)
- Prompt setting: F (fast: accepted program optimised with OpenBLAS), 4685 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 2105 | 2145 | 0.0534 | 17.1 |

## Holdout: 6/6 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok

Bit-exact (test and holdout, no tolerance): 1/12

## Outside the supported range: 0 correct, 6 rejected, 0 wrong, 0 crashed (of 6)

- outside/000 (Python raised): rejected
- outside/001 (Python raised): rejected
- outside/002 (Python raised): rejected
- outside/003 (Python raised): rejected
- outside/004 (Python raised): rejected
- outside/005 (Python raised): rejected

Total: 1 attempts, $0.0534, 2105 input / 2145 output tokens, 17.1 s of model time.
