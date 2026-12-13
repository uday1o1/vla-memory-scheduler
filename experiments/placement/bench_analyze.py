"""Transition speedup and latency parity from the committed placement runs,
without a GPU.

    python experiments/placement/bench_analyze.py
    python experiments/placement/bench_analyze.py --dir results   # a fresh run
    python experiments/placement/bench_analyze.py --sessions results/transition_sessions

For every committed placement run: the transition speedup at each step size
(evenly spaced mean time over nested) and the layers each placement moved; and the
steady-state latency difference, nested against upstream, at each residency
level. Runs at --max-k 14 follow the same adaptation paths on every machine,
so their move counts match and their speedups can be compared.
placement_bench_3090.json and placement_bench_4090.json follow other paths
(their move counts differ), so their speedups are not comparable with the
--max-k 14 runs. Latency on
one RTX 3090 depends on which placement is measured first, so where a run in
the other order exists the two are also averaged.

The transition cost is also summarized over fresh processes: the files in
data/transition_sessions_3090/ come from six processes on one RTX 3090, each
measuring the --max-k 14 paths five times, alternating which placement is
measured first; their speedups are given as mean (SD) by measurement order.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
SESSIONS = DATA / "transition_sessions_3090"
# Runs of the same paths in the opposite order: (first measured upstream, nested).
# The RTX 4090 pair differs in latency settings: the upstream-first run records
# 3 reps and no warmup setting, the nested-first run 5 reps and 3 warmup passes.
BOTH_ORDERS = [("placement_bench_3090new_k14.json", "placement_bench_3090new_swapped.json"),
               ("placement_bench_4090_k14.json", "placement_bench_4090_k14_nestedfirst.json"),
               ("placement_bench.json", "placement_bench_nestedfirst.json")]  # reproduce.sh


def pct(n: float, u: float) -> float:
    return 100 * (n - u) / u


def load_runs(directory: Path = DATA) -> dict:
    """Every placement run in directory, by file name."""
    return {f.name: json.loads(f.read_text()) for f in sorted(directory.glob("placement_bench*.json"))}


def speedups(d: dict) -> dict:
    """Upstream mean transition time over nested, and layers each moved, by step size."""
    t = d["transition"]
    return {g: {"x": t[g]["upstream"]["mean"] / t[g]["nested"]["mean"],
                "moves": (t[g]["upstream"]["moves"], t[g]["nested"]["moves"])} for g in t}


def sessions(directory: Path = SESSIONS) -> dict:
    """Speedup by step for each fresh process in directory, grouped by the
    placement it measured first: {"upstream": [{step: x}, ...], "nested": [...]}."""
    out = {"upstream": [], "nested": []}
    for f in sorted(directory.glob("s*_first.json")):
        d = json.loads(f.read_text())
        first = "nested" if "--nested-first" in d["meta"]["argv"] else "upstream"
        out[first].append({g: v["x"] for g, v in speedups(d).items()})
    return out


def latency_pct(d: dict) -> tuple[dict, float]:
    """Steady latency, nested against upstream in percent: mean over clips at
    each residency level, and over every clip and level pair."""
    lat = d["latency"]
    per_k = {k: statistics.mean(pct(c["nested"], c["upstream"]) for c in v.values())
             for k, v in lat.items()}
    every = [pct(c["nested"], c["upstream"]) for v in lat.values() for c in v.values()]
    return per_k, statistics.mean(every)


def both_orders(a: dict, b: dict) -> list:
    """Percent difference per clip and level pair, summed over two runs of the
    same pairs measured in opposite orders."""
    a, b = a["latency"], b["latency"]
    return [pct(a[k][c]["nested"] + b[k][c]["nested"], a[k][c]["upstream"] + b[k][c]["upstream"])
            for k in a for c in a[k]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=DATA)
    p.add_argument("--sessions", type=Path, default=SESSIONS)
    args = p.parse_args()
    runs = load_runs(args.dir)
    print(f"{'run':<36}{'step':>5}  " + "".join(f"{g:>12}" for g in ("1", "2", "3", "5", "8", "12")))
    for name, d in runs.items():
        sp = speedups(d)
        print(f"{name[15:-5].lstrip('_') or 'this run':<36}{'x':>5}  "
              + "".join(f"{v['x']:>11.2f}x" for v in sp.values()))
        print(f"{'':<36}{'moves':>5}  "
              + "".join(f"{str(v['moves'][0]) + '/' + str(v['moves'][1]):>12}" for v in sp.values()))

    print("\nSteady-state latency, nested against upstream, mean over clips:")
    for name, d in runs.items():
        per_k, every = latency_pct(d)
        print(f"  {name[15:-5].lstrip('_') or 'this run':<34}" + "  ".join(f"K={k} {p:+.3f}%" for k, p in per_k.items())
              + f"   all {every:+.3f}%")
    print("\nAveraged over both measurement orders:")
    for a_name, b_name in BOTH_ORDERS:
        if a_name not in runs or b_name not in runs:
            continue
        both = both_orders(runs[a_name], runs[b_name])
        print(f"  {a_name[15:-5].lstrip('_') or 'this run'} with {b_name[15:-5].lstrip('_') or 'this run'}: {statistics.mean(both):+.3f}% "
              f"over {len(both)} clip and level pairs")

    by_first = sessions(args.sessions) if args.sessions.is_dir() else {}
    if any(len(v) > 1 for v in by_first.values()):
        print(f"\nTransition speedup over fresh processes ({args.sessions.name}), mean (SD):")
        for first, procs in by_first.items():
            if len(procs) > 1:
                print(f"  {f'{first} first, {len(procs)} processes':<30}" + "".join(
                    f"{statistics.mean(p[g] for p in procs):>8.2f} ({statistics.stdev(p[g] for p in procs):.2f})"
                    for g in procs[0]))


if __name__ == "__main__":
    main()
