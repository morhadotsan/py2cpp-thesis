# kmeans_fit@one: holdout_failed

- Run: `20261103-170426_P0` (e5, trial 1)
- Prompt setting: P0 (strict pruned bundle), 55106 characters
- Model: claude-opus-5-5, effort high; tolerance rtol=1e-09, floor=1e-12

## Attempts

| # | stage | ok | tests passed | input tok | output tok | cost $ | seconds |
|---|---|---|---|---|---|---|---|
| 1 | tests | yes | 6/6 | 22910 | 7046 | 0.2555 | 59.4 |

## Holdout: 5/8 passed (release build; tests pass)

- holdout/000: ok
- holdout/001: FAILED: exit code 1
converged at tolerance: unsupported path

- holdout/002: ok
- holdout/003: ok
- holdout/004: ok
- holdout/005: ok
- holdout/006: FAILED: exit code 1
tol == 0 unsupported

- holdout/007: FAILED: exit code 1
converged at tolerance: unsupported path


Bit-exact (test and holdout, no tolerance): 11/14

## Outside the supported range: 0 correct, 3 rejected, 0 wrong, 0 crashed (of 3)

- outside/000 (Python raised): rejected
- outside/001 (Python raised): rejected
- outside/002 (Python raised): rejected

Total: 1 attempts, $0.2555, 22910 input / 7046 output tokens, 59.4 s of model time.
