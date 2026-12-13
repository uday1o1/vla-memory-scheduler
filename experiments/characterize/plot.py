"""The residency trade-off: latency and GPU memory against residency level.

    python experiments/characterize/plot.py   # figures/residency_tradeoff.{pdf,svg}

Latency is the mean of five calls at each level (data/calibration_3090.json)
and memory the GPU memory in use after a real call (total minus free)
(data/vram_per_k_3090.json), both on the trace host. The three profiles and
the deadline (data/profiles_3090.json; mid profile latency times 1.15) are
marked.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA, OUT = REPO / "data", REPO / "figures"
LAT, MEM = "#0072B2", "#D55E00"  # Okabe-Ito blue and vermillion

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "svg.fonttype": "none", "pdf.fonttype": 42,
                     "svg.hashsalt": "vla"})  # stable ids, so reruns are byte-identical
NO_DATE = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}


def main() -> None:
    cal = json.loads((DATA / "calibration_3090.json").read_text())["calibration"]
    vram = json.loads((DATA / "vram_per_k_3090.json").read_text())["by_k"]
    prof = json.loads((DATA / "profiles_3090.json").read_text())["profiles"]
    deadline = next(p for p in prof if p["name"] == "mid")["latency_s"] * 1.15

    ks = sorted(int(k) for k in cal)
    mk = sorted(int(k) for k in vram)
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.plot(ks, [cal[str(k)]["mean_s"] for k in ks], "-o", color=LAT, ms=3, lw=1.3,
            label="latency per call")
    ax.axhline(deadline, color="#222", ls="--", lw=0.9)
    ax.text(0.5, deadline + 0.4, f"deadline {deadline:.2f} s", fontsize=7)
    ax.set_xlabel("resident language-model layers, K")
    ax.set_ylabel("latency per call (s)", color=LAT)
    ax.tick_params(axis="y", colors=LAT)
    ax.set_ylim(0, 29)

    ax2 = ax.twinx()
    ax2.plot(mk, [vram[str(k)]["process_used_gb"] for k in mk], "-s", color=MEM, ms=3,
             lw=1.3, label="GPU memory in use")
    ax2.set_ylabel("GPU memory in use (GB)", color=MEM)
    ax2.tick_params(axis="y", colors=MEM)
    ax2.set_ylim(0, 20)

    for p in prof:
        ax.plot(p["k"], p["latency_s"], "o", ms=7, mfc="none", mec="#222", mew=1.0)
        off = {"fast": (-16, -20), "mid": (0, -24), "compact": (0, 8)}[p["name"]]
        ax.annotate(f"{p['name']}\nK={p['k']}", (p["k"], p["latency_s"]), xytext=off,
                    textcoords="offset points", ha="center", fontsize=7)
    lines = ax.get_lines()[:1] + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=False)
    ax.set_xlim(-1, 35)
    fig.tight_layout(pad=0.3)
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / f"residency_tradeoff.{ext}", metadata=NO_DATE[ext])
    print(f"Saved {OUT / 'residency_tradeoff.pdf'} and .svg")


if __name__ == "__main__":
    main()
