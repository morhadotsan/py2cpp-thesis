# silhouette_score@one: accepted

- Run: `20261103-172926_P` (e5, trial 3)
- Prompt setting: P (pruned bundle), 49935 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 21762 | 2981 | 0.0640 | 25.3 |

## Holdout: 6/6 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: ok
- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok

Bit-exact (test and holdout, no tolerance): 8/12

## Negative tests (outside the supported range): 3/3 passed (0 correct, 3 rejected, 0 wrong, 0 crashed)

- outside/000 (Python raised): rejected, passed
- outside/001 (Python raised): rejected, passed
- outside/002 (Python raised): rejected, passed
