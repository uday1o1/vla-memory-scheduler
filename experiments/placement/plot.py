"""The cost of a residency change: placement and demotion.

    python experiments/placement/plot.py   # figures/change_cost.{pdf,svg}

(a) Transition time with evenly spaced placement over that with nested
placement, by the nominal step of the benchmark's adaptation path, from the runs
at --max-k 14, which follow the same paths on every machine. The six fresh
processes in data/transition_sessions_3090/ are drawn per process with the
mean of each measurement order; single sessions from other machines are
drawn as markers.
(b) Median time of each kind of change in the demotion runs
(data/eviction_*_3090.json), averaged over the two orders, with copy back and
with a host copy kept.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.placement import bench_analyze, eviction_analyze  # noqa: E402

DATA, OUT = REPO / "data", REPO / "figures"
EVEN_FIRST, NEST_FIRST = "#0072B2", "#E69F00"  # Okabe-Ito
COPY, CLEAN = "#D55E00", "#009E73"
# Single sessions from other machines: file, label, marker. The transition part
# of placement_bench_3090new_swapped.json measured evenly spaced placement first.
SINGLE = [
    ("placement_bench_3090new_k14.json", "RTX 3090, second host", "o"),
    ("placement_bench_3090new_swapped.json", None, "o"),
    ("placement_bench_3090new_partA_swapped.json", None, "o"),
    ("placement_bench_4090_k14.json", "RTX 4090", "P"),
    ("placement_bench_4090_k14_nestedfirst.json", None, "P"),
    ("placement_bench_5070ti.json", "RTX 5070 Ti, one order", "D"),
]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "svg.fonttype": "none", "pdf.fonttype": 42,
                     "svg.hashsalt": "vla"})  # stable ids, so reruns are byte-identical
NO_DATE = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}


def speedup_panel(ax) -> None:
    runs = bench_analyze.load_runs()
    steps = list(bench_analyze.speedups(runs["placement_bench_4090_k14.json"]))
    x = range(len(steps))
    for name, label, marker in SINGLE:
        sp = [v["x"] for v in bench_analyze.speedups(runs[name]).values()]
        ax.scatter(x, sp, marker=marker, s=16, facecolors="none", edgecolors="#777",
                   linewidths=0.8, label=label, zorder=2)
    for first, color, label in (("upstream", EVEN_FIRST, "evenly spaced first"),
                                ("nested", NEST_FIRST, "nested first")):
        procs = [list(p.values()) for p in bench_analyze.sessions()[first]]
        if not procs:
            continue
        for i, sp in enumerate(procs):
            ax.scatter([j + (0.08 if first == "nested" else -0.08) for j in x], sp, s=10,
                       color=color, zorder=3)
        ax.plot(x, [statistics.mean(c) for c in zip(*procs)], color=color, lw=1.3,
                label=f"RTX 3090, {len(procs)} processes, {label}", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1, 60)  # room above the data for the legend
    ax.set_yticks([1, 2, 5, 10, 20])
    ax.set_yticklabels(["1", "2", "5", "10", "20"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(steps)
    ax.set_xlabel("nominal path step (levels)")
    ax.set_ylabel("transition time,\nevenly spaced / nested")
    ax.set_title("(a) placement", loc="left")
    ax.legend(frameon=False, loc="upper right")


def demotion_panel(ax) -> None:
    table = eviction_analyze.change_table(eviction_analyze.load_all())
    labels, copy, clean, ratio = [], [], [], []
    for (pr, de), row in table.items():
        labels.append(f"demote\n{de}" if de else f"promote\n{pr}")
        copy.append(statistics.mean(row["cells"][:2]))
        clean.append(statistics.mean(row["cells"][2:]))
        ratio.append(row["ratio"] if de else None)
    x = range(len(labels))
    w = 0.38
    ax.bar([i - w / 2 for i in x], copy, w, color=COPY, label="copy back (upstream)")
    ax.bar([i + w / 2 for i in x], clean, w, color=CLEAN, label="host copy kept")
    for i, r in zip(x, ratio):
        if r:
            ax.text(i, copy[i] + 0.1, f"{r:.1f}x", ha="center", fontsize=7)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=0, fontsize=7)
    ax.set_ylabel("median change time (s)")
    ax.set_title("(b) demotion, trace host", loc="left")
    ax.set_ylim(0, max(copy) * 1.18)
    ax.legend(frameon=False, loc="upper right")


def main() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.05, 1]})
    speedup_panel(a)
    demotion_panel(b)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / f"change_cost.{ext}", metadata=NO_DATE[ext])
    print(f"Saved {OUT / 'change_cost.pdf'} and .svg")


if __name__ == "__main__":
    main()
