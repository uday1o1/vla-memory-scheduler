"""Transition speedup and latency parity from the committed placement runs,
without a GPU.

    python experiments/placement/bench_analyze.py
    python experiments/placement/bench_analyze.py --dir results   # a fresh run

For every committed placement run: the mean transition time of each placement
at each step size, its speedup and the layers each moved; and the
steady-state latency difference, nested against upstream, at each residency
level. Runs at --max-k 14 follow the same adaptation paths on every machine,
so their move counts match and their speedups can be compared.
placement_bench_3090.json and placement_bench_4090.json follow other paths
(their move counts differ), so their speedups are not comparable with the
--max-k 14 runs. Latency on
one RTX 3090 depends on which placement is measured first, so where a run in
the other order exists the two are also averaged.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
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


if __name__ == "__main__":
    main()
