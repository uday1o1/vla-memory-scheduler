"""Analysis of the static versus profile-switching experiment.

Primary metric is deadline-miss rate. Completion rate
is reported alongside it because the two arms can fail differently: a run that
never produces a trajectory misses every deadline, but it is a different
failure from one that produces trajectories too slowly, and collapsing them
would hide which is happening.

The paired Wilcoxon signed-rank test is applied per pressure level across
repetitions. Where every paired difference is zero the test is not reported,
since a test on identical arms carries no information; that case is stated
plainly instead.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import rankdata, wilcoxon


def rank_biserial(a: list[float], b: list[float]) -> float:
    """Matched-pairs rank-biserial correlation, ties given their mean rank."""
    diffs = [x - y for x, y in zip(a, b) if x != y]
    if not diffs:
        return 0.0
    ranks = rankdata([abs(d) for d in diffs])
    pos = sum(r for r, d in zip(ranks, diffs) if d > 0)
    neg = sum(r for r, d in zip(ranks, diffs) if d < 0)
    return (pos - neg) / (pos + neg)


def by_pressure(records: list) -> dict:
    """Records keyed by pressure level, then policy."""
    by = defaultdict(dict)
    for r in records:
        by[r["pressure_gb"]][r["policy"]] = r
    return by


def summary(r: dict) -> dict:
    """Completion, miss rate and latency of one arm at one pressure level."""
    reps = r["reps"]
    lats = [l for x in reps for l in x["latencies"]]
    return {"completion": statistics.mean(x["completion_rate"] for x in reps),
            "miss": statistics.mean(x["miss_rate"] for x in reps),
            "mean": statistics.mean(lats) if lats else float("nan"),
            "p95": sorted(lats)[int(0.95 * len(lats))] if lats else float("nan"),
            "profile": r["profile_chosen"]["name"] if r["profile_chosen"] else "none"}


def miss_test(s: dict, w: dict) -> dict:
    """Paired miss-rate comparison, switching against static, by repetition.
    W, p and rank-biserial are None when every paired difference is zero."""
    a = [x["miss_rate"] for x in s["reps"]]
    b = [x["miss_rate"] for x in w["reps"]]
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    diffs = [y - x for x, y in zip(a, b)]
    out = {"n": n, "diffs": diffs, "W": None, "p": None, "rb": None}
    if not all(d == 0 for d in diffs):
        out["W"], out["p"] = wilcoxon(b, a)
        out["rb"] = rank_biserial(b, a)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[2] / "data" / "switch_results_3090.json")
    args = p.parse_args()

    records = json.loads(args.input.read_text())
    if not records:
        print("no records")
        return

    deadline = records[0]["deadline_s"]
    print(f"Deadline: {deadline:.3f}s\n")

    by = by_pressure(records)

    print("=== Per pressure level ===")
    print(f"{'pressure':<11}{'policy':<12}{'profile':<10}{'completion':<13}"
          f"{'miss rate':<12}{'mean lat':<11}{'p95 lat'}")
    for pressure in sorted(by):
        for policy in ("static", "switching"):
            r = by[pressure].get(policy)
            if r is None:
                continue
            m = summary(r)
            print(f"{pressure:<11.1f}{policy:<12}{m['profile']:<10}{m['completion']:<13.2f}"
                  f"{m['miss']:<12.2f}{m['mean']:<11.2f}{m['p95']:.2f}")
        print()

    print("=== Paired comparison per pressure level (miss rate, by repetition) ===")
    for pressure in sorted(by):
        s = by[pressure].get("static")
        w = by[pressure].get("switching")
        if not s or not w:
            continue
        try:
            t = miss_test(s, w)
        except Exception as e:
            print(f"  {pressure:>5.1f}GB  n={min(len(s['reps']), len(w['reps']))}  "
                  f"test unavailable: {e}")
            continue
        n, diffs = t["n"], t["diffs"]
        if t["p"] is None:
            print(f"  {pressure:>5.1f}GB  n={n}  arms identical on every repetition; "
                  f"no test applied")
            continue
        direction = "switching better" if statistics.mean(diffs) < 0 else "static better"
        print(f"  {pressure:>5.1f}GB  n={n}  W={t['W']:.1f}  p={t['p']:.4f}  "
              f"rank-biserial={t['rb']:+.3f}  mean diff={statistics.mean(diffs):+.3f} "
              f"({direction})")

    print("\n=== Completion rate, which separates the arms where both miss ===")
    for pressure in sorted(by):
        s = by[pressure].get("static")
        w = by[pressure].get("switching")
        if not s or not w:
            continue
        cs = statistics.mean(x["completion_rate"] for x in s["reps"])
        cw = statistics.mean(x["completion_rate"] for x in w["reps"])
        note = ""
        if cs == 0 and cw > 0:
            note = "  <- static fails outright, switching completes"
        print(f"  {pressure:>5.1f}GB  static={cs:.2f}  switching={cw:.2f}{note}")


if __name__ == "__main__":
    main()
