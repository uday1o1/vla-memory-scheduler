"""Figures for the trace experiment, and an animation of one run for the demo.

    python experiments/trace/plot.py                    # figures/trace_*.{pdf,svg}
    python experiments/trace/plot.py --animate out.mp4  # also the figures; needs ffmpeg

The timeline shows one repetition call by call: the tenant's demand, and
each call's latency with the residency change charged to it, against the
deadline. The three arms shown are the upstream
mechanisms (evenly spaced placement, copy demotion), evenly spaced placement
with a host copy kept, and nested placement with a host
copy kept. The bar chart counts misses caused by a residency change for every
switching arm, and the sensitivity figure rescores the share of calls with
both parties served against deadlines other than the one fixed before the
run, for five arms that do not read the deadline: switching with both
corrections and with the upstream mechanisms (two calls per phase), startup
selection, static compact and static fast.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "svg.fonttype": "none", "pdf.fonttype": 42,
                     "svg.hashsalt": "vla"})  # stable ids, so reruns are byte-identical
NO_DATE = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}

REPO = Path(__file__).resolve().parents[2]
SHOWN = {
    ("runtime", "upstream", "copy"): ("Upstream mechanisms: evenly spaced, copy back", "#b5452f"),
    ("runtime", "upstream", "clean"): ("Evenly spaced, host copy", "#d9a520"),
    ("runtime", "nested", "clean"): ("Nested, host copy", "#2f6db5"),
}


def arm(r):
    a = r["args"]
    return (a["policy"], a["placement"], a["demotion"]), int(a["phase_calls"])


def timeline(runs, phase_calls, rep, ax_top, ax_bot, upto=None):
    sel = {arm(r)[0]: r for r in runs
           if arm(r)[1] == phase_calls and r["rep"] == rep and arm(r)[0] in SHOWN}
    any_run = next(iter(sel.values()))
    n = len(any_run["demands"]) if upto is None else upto
    x = range(n)
    ax_top.step(x, any_run["demands"][:n], where="mid", color="#555", lw=1.5)
    ax_top.set_ylabel("demand\n(GB)")
    ax_top.set_ylim(-0.5, max(any_run["demands"]) + 1.5)
    for key, (label, color) in SHOWN.items():
        r = sel.get(key)
        if r is None:
            continue
        calls = r["calls"][:n]
        ys = [c["total_s"] if c["total_s"] is not None else float("nan") for c in calls]
        ax_bot.plot(range(len(ys)), ys, marker="o", ms=3, lw=1.2, color=color, label=label)
    d = any_run["deadline_s"]
    ax_bot.axhline(d, color="#222", ls="--", lw=1)
    ax_bot.text(len(any_run["demands"]) - 0.5, d, f"deadline {d:.2f} s ", va="bottom",
                ha="right", fontsize=7, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax_bot.set_xlabel("call")
    ax_bot.set_ylabel("latency including\nresidency change (s)")
    ax_bot.set_xlim(-0.5, len(any_run["demands"]) - 0.5)
    ax_top.legend(*ax_bot.get_legend_handles_labels(), fontsize=7, loc="lower left",
                  bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, borderaxespad=0.2)


# The two-by-two first, upstream mechanisms to both corrections, then the policy
# that changes less often.
BAR_ORDER = [
    (("runtime", "upstream", "copy"), "upstream mechanisms\nevenly spaced\ncopy back"),
    (("runtime", "nested", "copy"), "nested\ncopy back"),
    (("runtime", "upstream", "clean"), "evenly spaced\nhost copy"),
    (("runtime", "nested", "clean"), "nested\nhost copy"),
    (("deadline", "upstream", "copy"), "deadline policy\nevenly spaced\ncopy back"),
    (("deadline", "nested", "copy"), "deadline policy\nnested\ncopy back"),
]


def bars(runs, ax):
    """Mean per arm, with every repetition drawn as a point over its bar."""
    acc = defaultdict(list)
    for r in runs:
        key, L = arm(r)
        d = r["deadline_s"]
        acc[(key, L)].append(sum(1 for c in r["calls"] if c["inference_s"] is not None
                                 and c["inference_s"] <= d < c["total_s"]))
    keys = [(k, lab) for k, lab in BAR_ORDER if any(kk == k for kk, _ in acc)]
    churns = sorted({L for k, L in acc if k[0] in ("runtime", "deadline")}, reverse=True)
    w = 0.8 / len(churns)
    for j, L in enumerate(churns):
        xs = [i + j * w for i in range(len(keys))]
        ys = [statistics.mean(acc[(k, L)]) if acc.get((k, L)) else 0 for k, _ in keys]
        ax.bar(xs, ys, width=w, color=["#9bb8d9", "#2f6db5"][j % 2],
               label=f"{L} calls per phase")
        for x, (k, _) in zip(xs, keys):
            pts = acc.get((k, L), [])
            jit = [x + w * 0.3 * ((i % 5) - 2) / 2 for i in range(len(pts))]
            ax.scatter(jit, pts, s=8, color="#222", zorder=3)
    ax.set_xticks([i + w * (len(churns) - 1) / 2 for i in range(len(keys))])
    ax.set_xticklabels([lab for _, lab in keys], fontsize=7)
    ax.set_ylabel("misses caused by a residency change\n(per 48-call run)")
    ax.legend(fontsize=8)


# Arms rescored against other deadlines: (policy, placement, demotion), calls
# per phase, label, colour, line style. Static and startup arms ran at 6 calls
# per phase only; they never change residency, so the churn rate cannot
# affect them.
SENSITIVITY = [
    (("runtime", "nested", "clean"), 2, "switching, both corrections", "#2f6db5", "-"),
    (("runtime", "upstream", "copy"), 2, "switching, upstream mechanisms", "#b5452f", "-"),
    (("startup", "nested", "copy"), 6, "startup selection", "#222222", "-"),
    (("static_compact", "nested", "copy"), 6, "static compact", "#777777", "--"),
    (("static_fast", "nested", "copy"), 6, "static fast", "#777777", ":"),
]


def sensitivity(runs, ax):
    """Share of calls with both parties served against the deadline.

    Only the deadline policy reads the deadline, so the recorded calls of
    every other arm can be scored against any deadline after the fact. The
    grey vertical line is the deadline fixed before the run.
    """
    mid = runs[0]["deadline_s"] / 1.15
    mults = [1.0 + i * 0.005 for i in range(101)]
    for key, L, label, color, ls in SENSITIVITY:
        rs = [r for r in runs if arm(r) == (key, L)]
        ys = [statistics.mean(sum(c["total_s"] is not None and c["total_s"] <= mid * m
                                  and c["tenant_admitted"] for c in r["calls"]) / len(r["demands"])
                              for r in rs) for m in mults]
        ax.plot(mults, ys, color=color, ls=ls, lw=1.4, label=label)
    ax.axvline(1.15, color="#bbbbbb", ls="-", lw=0.8)
    ax.set_xlabel("deadline, multiple of the mid profile's latency")
    ax.set_ylabel("share of calls\nwith both served")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=REPO / "data" / "trace_results_3090.json")
    p.add_argument("--outdir", type=Path, default=REPO / "figures")
    p.add_argument("--phase-calls", type=int, default=2)
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--animate", type=Path, default=None)
    args = p.parse_args()
    runs = json.loads(args.input.read_text())["runs"]
    args.outdir.mkdir(exist_ok=True)

    def save(fig, name):
        fig.tight_layout(pad=0.3)
        for ext in ("pdf", "svg"):
            fig.savefig(args.outdir / f"{name}.{ext}", metadata=NO_DATE[ext])

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.0, 2.7), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 2.6]})
    timeline(runs, args.phase_calls, args.rep, a1, a2)
    save(fig, f"trace_timeline_L{args.phase_calls}")

    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    bars(runs, ax)
    save(fig, "trace_transition_misses")

    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    sensitivity(runs, ax)
    save(fig, "trace_deadline_sensitivity")
    print(f"Saved figures to {args.outdir}")

    if args.animate:
        from matplotlib.animation import FFMpegWriter
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 3]})
        n = len(runs[0]["demands"])
        writer = FFMpegWriter(fps=4)
        with writer.saving(fig, str(args.animate), dpi=120):
            for upto in range(1, n + 1):
                a1.clear(); a2.clear()
                timeline(runs, args.phase_calls, args.rep, a1, a2, upto=upto)
                ymax = max((c["total_s"] or 0) for r in runs for c in r["calls"]
                           if arm(r)[0] in SHOWN)
                a2.set_ylim(0, ymax * 1.1)
                fig.tight_layout()
                writer.grab_frame()
        print(f"Saved animation to {args.animate}")


if __name__ == "__main__":
    main()
