"""Batch translation runs for experiments E2, E3 and E5, without the UI. Costs API money.

Usage: python py2cpp/experiment.py <label> [<settings> <trials> [example ...]]
    python py2cpp/experiment.py e3 S,W,P 3                                     # all 8 examples
    python py2cpp/experiment.py e5 P0,P 3 kmeans_fit@one silhouette_score@one
    python py2cpp/experiment.py e3                                             # summary only, no API calls

Runs go trial by trial (every example and setting once, then again), so a stop leaves a balanced
sample. Runs already finished under the same label are skipped, so after a stop the same command
continues. The batch stops at the first provider error or when the budget is reached; those runs
don't count as finished and are tried again next time.
"""

import json
import sys

import config
import translate
import verify

EXAMPLES = ["own_numpy", "standard_scaler", "minmax_scaler", "euclidean_distances", "kmeans_predict",
            "silhouette_score", "kmeans_fit", "lab_normalise"]
NOT_FINISHED = ("provider_error", "budget_exhausted")


def reports(label):
    """Finished runs under a label, oldest first."""
    found = []
    for path in sorted(config.RUNS_DIR.glob("*/*/report.json")):
        r = json.loads(path.read_text())
        if r["label"] != label or r["status"] in NOT_FINISHED:
            continue
        h, outputs = r["holdout"], path.parent / "release_out"
        if h and "bit_exact" not in h and outputs.exists():  # runs from before 3 Nov: compare the saved outputs
            h["bit_exact"] = verify.bit_exact(r["example"], outputs)
            path.write_text(json.dumps(r, indent=1))
        found.append(r)
    return found


def run(label, settings, trials, examples=None):
    examples = examples or EXAMPLES
    bad = [s for s in settings if s not in translate.SETTINGS]
    bad += [e for e in examples if not (config.RUNS_DIR / e / "cases" / "spec.json").exists()]
    if bad:
        raise SystemExit(f"unknown setting, or example without recorded cases: {', '.join(bad)}")
    print(f"spent so far ${translate.spent():.2f} of ${config.BUDGET_USD:.2f}")
    done ={(r["example"], r["setting"], r.get("trial")) for r in reports(label)}
    todo = [(e, s, t) for t in range(1, trials + 1) for e in examples for s in settings if (e, s, t) not in done]
    print(f"{len(todo)} runs to do ({len(done)} already finished under '{label}')")
    for number, (example, setting, trial) in enumerate(todo, 1):
        r = verify.translate_and_verify(example, setting, label=label, trial=trial)
        t = r["totals"]
        print(f"[{number}/{len(todo)}] {example} {setting} trial {trial}: {r['status']}, {t['attempts']} attempts, "
              f"${t['cost_usd']:.4f} -> runs/{example}/{r['run']}", flush=True)
        if r["status"] in NOT_FINISHED:
            print(f"stopped: {r['error']}")
            return False
    return True


def summary(label):
    """One row per example and setting: counts with denominators, as the thesis reports them."""
    rows = {}
    for r in reports(label):
        row = rows.setdefault((r["example"], r["setting"]), {"example": r["example"], "setting": r["setting"],
                                                            "runs": 0, "first_ok": 0, "tests_ok": 0, "holdout_ok": 0,
                                                            "outside_wrong": 0, "attempts": 0, "cost_usd": 0.0,
                                                            "exact": 0, "cases": 0})
        t, exact = r["totals"], (r["holdout"] or {}).get("bit_exact") or {}
        row["exact"] += exact.get("exact", 0)
        row["cases"] += exact.get("total", 0)
        row["runs"] += 1
        row["first_ok"] += t["first_attempt_ok"]
        row["tests_ok"] += t["tests_ok"]
        row["holdout_ok"] += t["holdout_ok"]
        row["outside_wrong"] += t.get("outside_wrong") or 0  # missing in runs from before 2 Nov
        row["attempts"] += t["attempts"]
        row["cost_usd"] += t["cost_usd"]
    return list(rows.values())


def print_summary(label):
    rows = summary(label)
    print(f"\n{'example':<28}{'set':<5}{'runs':>5}{'1st ok':>8}{'tests ok':>10}{'holdout ok':>12}"
          f"{'negative wrong':>15}{'attempts':>10}{'cost $':>9}{'bit-exact cases':>17}")
    for r in rows:
        n = r["runs"]
        print(f"{r['example']:<28}{r['setting']:<5}{n:>5}{r['first_ok']:>6}/{n}{r['tests_ok']:>8}/{n}"
              f"{r['holdout_ok']:>10}/{n}{r['outside_wrong']:>15}{r['attempts'] / n:>10.1f}{r['cost_usd']:>9.2f}"
              f"{r['exact']:>12}/{r['cases']:<4}")
    print(f"total cost ${sum(r['cost_usd'] for r in rows):.2f} over {sum(r['runs'] for r in rows)} runs")


if __name__ == "__main__":
    label = sys.argv[1]
    if len(sys.argv) > 2:
        run(label, sys.argv[2].split(","), int(sys.argv[3]), sys.argv[4:] or None)
    print_summary(label)
