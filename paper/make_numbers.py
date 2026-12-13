"""Writes numbers.tex: one LaTeX macro for every result number the paper
prints, recomputed from data/ each time it runs.

Where an analysis script exists (experiments/trace, switching and placement),
values come from the same functions it prints from, so the paper and that
analysis cannot disagree; the other values are computed here directly from
the logs. Most claims the text makes about a number (a direction, a
quantifier such as "every" or "none", a bound such as "at most", a
significance threshold) are asserted here on unrounded values. A failed
assert stops the run before numbers.tex is written.

Bounds are printed rounded outward (lower bounds down, upper bounds up), so a
printed bound holds for the unrounded value. Ranges of values are printed as
their rounded minimum and maximum.

Usage:  python paper/make_numbers.py
"""
from __future__ import annotations

import collections
import json
import math
import re
import statistics
import sys
from itertools import product
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent
DATA = REPO / "data"
sys.path.insert(0, str(REPO))

from scipy.stats import wilcoxon  # noqa: E402

from experiments.placement import bench_analyze, eviction_analyze  # noqa: E402
from experiments.switching import analyze as switching  # noqa: E402
from experiments.trace import analyze as trace  # noqa: E402
from scheduler.placement import max_gap, nested_placement, upstream_placement  # noqa: E402

# Figures cited from the upstream paper [roh2026oomfree], not measured here:
# its latency per call on an RTX 5070 Ti with 28 of 36 language-model layers
# resident and clocks locked.
CITED_UPSTREAM_LATENCY = "4.09"
CITED_UPSTREAM_K = "28"

ALPHA = 0.05
SESSIONS = DATA / "transition_sessions_3090"


# ---------------------------------------------------------------- helpers

def put(out, name, value):
    """Adds one macro. LaTeX command names are letters only."""
    assert re.fullmatch(r"[A-Z][A-Za-z]+", name), f"bad macro name {name}"
    assert name not in out, f"macro {name} defined twice"
    out[name] = str(value)


def f(x, places=2):
    """A value, rounded half away from zero (never half-to-even)."""
    q = 10 ** places
    v = math.floor(abs(x) * q + 0.5) / q
    return f"{math.copysign(v, x) if v else 0.0:.{places}f}"


def lo(x, places=2):
    """A lower bound, rounded down, so 'at least lo(x)' holds for x."""
    q = 10 ** places
    return f"{math.floor(x * q + 1e-9) / q:.{places}f}"


def hi(x, places=2):
    """An upper bound, rounded up, so 'at most hi(x)' holds for x."""
    q = 10 ** places
    return f"{math.ceil(x * q - 1e-9) / q:.{places}f}"


def pval(p):
    """A p-value to two significant digits, or more where two would sit
    exactly on a rounding tie (0.0625 stays 0.0625, not 0.062 or 0.063)."""
    assert p is not None and 0 < p <= 1
    for sig in (2, 3, 4):
        places = sig - 1 - math.floor(math.log10(p))
        scaled = p * 10 ** places
        if abs(scaled - math.floor(scaled) - 0.5) > 1e-9:
            return f(p, max(places, 2))
    raise AssertionError(p)


def eighths(x):
    """A mean of whole counts over 8 repetitions, printed exactly (5.375)."""
    assert abs(x * 8 - round(x * 8)) < 1e-9, x
    return f"{round(x * 8) / 8:g}"


def signed(n):
    """A signed whole number in math mode, so the minus sign is a minus."""
    return f"${n:+d}$" if n else "$0$"


def calls(rate):
    """A rate over 48 calls as a count of calls, which must be whole."""
    n = rate * trace_calls()
    assert abs(n - round(n)) < 1e-9, n
    return int(round(n))


def trace_calls():
    return len(RUNS[0]["demands"])


def holm(ps):
    """Holm-adjusted p-values in the input order."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


# ---------------------------------------------------------------- data

DATA_T, RUNS, ROWS = trace.load(DATA / "trace_results_3090.json")
ARMS = {arm: trace.arm_means(list(reps.values())) for arm, reps in ROWS.items()}
STARTUP = ("startup", "nested", "copy", 6)
FAST = ("static_fast", "nested", "copy", 6)
COMPACT = ("static_compact", "nested", "copy", 6)


def rt(placement, demotion, L, policy="runtime"):
    return (policy, placement, demotion, L)


def cmp(key, a, b):
    c = trace.paired(ROWS, key, a, b)
    assert c is not None and c["n"] == 8, (a, b)
    return c


# ---------------------------------------------------------------- sections

def design(out):
    """The trace design and the statistics every section relies on."""
    put(out, "TraceRuns", len(RUNS))
    assert len(RUNS) == 120 and len(ARMS) == 15
    assert all(len(r) == 8 for r in ROWS.values())
    assert trace_calls() == 48
    deadline = RUNS[0]["deadline_s"]
    assert all(r["deadline_s"] == deadline for r in RUNS)
    put(out, "Deadline", f(deadline))
    assert all(r.get("error") is None for r in RUNS)
    assert sum(a["oom"] for a in ARMS.values()) == 0  # "No trace run ran out of memory"
    assert sum("rerun_of_error" in r for r in RUNS) == 3  # three runs repeated in place
    # Both churn rates put the same number of calls at each demand level.
    assert all(sorted(collections.Counter(c["demand_gb"] for c in r["calls"]).items())
               == [(0.0, 18), (8.0, 18), (11.0, 12)] for r in RUNS)

    # Smallest attainable p with eight pairs, and how many differing pairs
    # p < 0.05 needs: k differing pairs, distinct magnitudes, all one sign.
    p_min = wilcoxon([1, 2, 3, 4, 5, 6, 7, 8], [0] * 8).pvalue
    assert abs(p_min - 2 / 256) < 1e-12
    put(out, "MinP", pval(p_min))
    need = next(k for k in range(1, 9)
                if wilcoxon(list(range(1, k + 1)) + [0] * (8 - k), [0] * 8,
                            zero_method="wilcox").pvalue < ALPHA)
    assert need == 6
    # with six differing pairs one of them in the other direction is already too many
    assert wilcoxon([-1, 2, 3, 4, 5, 6, 0, 0], [0] * 8, zero_method="wilcox").pvalue >= ALPHA
    put(out, "MinPairsDetect", ["", "one", "two", "three", "four", "five", "six"][need])
    out["_pmin"] = p_min

    # Budgets on this card: fast fits only when the tenant is idle, mid at
    # 8 GB, only compact at 11 GB.
    prof = json.loads((DATA / "profiles_3090.json").read_text())["profiles"]
    by = {p["name"]: p for p in prof}
    total = RUNS[0]["total_gb"]
    fits = lambda demand: [p["name"] for p in prof if p["footprint_gb"] <= total - demand - 1]  # noqa: E731
    assert fits(0) == ["fast", "mid", "compact"] and fits(8) == ["mid", "compact"]
    assert fits(11) == ["compact"]
    assert [by[n]["k"] for n in ("fast", "mid", "compact")] == [33, 24, 16]
    assert abs(deadline - by["mid"]["latency_s"] * 1.15) < 1e-9
    assert by["fast"]["latency_s"] <= deadline and by["mid"]["latency_s"] <= deadline
    assert by["compact"]["latency_s"] > deadline
    # only the fast profile is within 1.15 times its own latency
    assert min(by["mid"]["latency_s"], by["compact"]["latency_s"]) > 1.15 * by["fast"]["latency_s"]
    # one clip per repetition; two of six clips used twice
    clip_of = {r["rep"]: r["clip_id"] for r in RUNS}
    assert all(r["clip_id"] == clip_of[r["rep"]] for r in RUNS)
    assert sorted(collections.Counter(clip_of.values()).values()) == [1, 1, 1, 1, 2, 2]
    # the tenant's demand pattern, one pass at 6 calls per phase, three at 2
    pattern = (8.0, 11.0, 8.0, 0.0, 8.0, 0.0, 11.0, 0.0)
    for r in RUNS:
        L = trace.arm_name(r)[3]
        assert r["demands"] == [g for g in pattern for _ in range(L)] * (6 // L)
        assert [c["demand_gb"] for c in r["calls"]] == r["demands"]
    # arm order shuffled: a different order in every repetition
    def order(rep):
        return tuple(trace.arm_name(r) for r in sorted(
            (r for r in RUNS if r["rep"] == rep), key=lambda r: r["position"]))
    assert len({order(rep) for rep in clip_of}) == 8
    # static and startup arms never change residency
    assert all(not c["switched_from"] for r in RUNS
               if trace.arm_name(r)[0] in ("static_fast", "static_compact", "startup")
               for c in r["calls"])
    # switching never refuses the tenant
    assert all(a["refused_rate"] == 0 for arm, a in ARMS.items()
               if arm[0] in ("runtime", "deadline"))


def primary(out):
    """The primary family, Holm within it, and the wording rule."""
    fam = [
        ("UpBoth", "both served: upstream mechanisms vs.\\ startup", "both_served",
         rt("upstream", "copy", 2), STARTUP, "fewer"),
        ("BestBoth", "both served: both corrections vs.\\ startup", "both_served",
         rt("nested", "clean", 2), STARTUP, "none"),
        ("Demotion", "change-caused misses: host copy vs.\\ copy back (evenly spaced)", "transition_misses",
         rt("upstream", "clean", 2), rt("upstream", "copy", 2), "fewer"),
        ("Placement", "change-caused misses: nested vs.\\ evenly spaced (copy back)", "transition_misses",
         rt("nested", "copy", 2), rt("upstream", "copy", 2), "none"),
        ("Deadline", "misses: deadline-aware vs.\\ switching (nested, copy back)", "miss_rate",
         rt("nested", "copy", 2, "deadline"), rt("nested", "copy", 2), "fewer"),
    ]
    cs = [cmp(key, a, b) for _, _, key, a, b, _ in fam]
    adj = holm([c["p"] for c in cs])
    rows = []
    for (name, label, key, a, b, word), c, pa in zip(fam, cs, adj):
        # The wording rule: a direction only where the adjusted p is below 0.05.
        got = "none" if pa >= ALPHA else ("fewer" if c["mean_x"] < c["mean_y"] else "more")
        assert got == word, (name, got, word, pa)
        put(out, f"Prim{name}P", pval(c["p"]))
        put(out, f"Prim{name}Padj", pval(pa))
        fmt = (lambda v: f(v, 3)) if key in ("both_served", "miss_rate") else eighths
        rows.append(f"{label} & {fmt(c['mean_x'])} vs.\\ {fmt(c['mean_y'])} & "
                    f"{pval(c['p'])} & {pval(pa)} \\\\")
    put(out, "PrimRows", "\n".join(rows))
    assert ALPHA * 0.9 < adj[0] < ALPHA  # the headline passes Holm narrowly
    out["_family"] = dict(zip([x[0] for x in fam], zip(cs, adj)))


def trace_main(out):
    """Table IV, the static policies and the comparison with startup selection."""
    fast, compact, startup = ARMS[FAST], ARMS[COMPACT], ARMS[STARTUP]
    put(out, "StaticFastRefused", f(fast["refused_rate"], 3))
    put(out, "StaticCompactMiss", f(compact["miss_rate"], 3))
    put(out, "StartupBoth", f(startup["both_served"], 3))
    put(out, "StartupRefused", f(startup["refused_rate"], 3))
    assert fast["miss_rate"] == 0 and compact["refused_rate"] == 0 and startup["miss_rate"] == 0
    # static fast refuses whenever the tenant asks; startup only in the 11 GB phases;
    # startup holds the mid profile throughout, the best fixed profile in hindsight.
    for r in RUNS:
        pol = trace.arm_name(r)[0]
        for c in r["calls"]:
            if pol == "static_fast":
                assert (not c["tenant_admitted"]) == (c["demand_gb"] > 0)
            if pol == "startup":
                assert (not c["tenant_admitted"]) == (c["demand_gb"] == 11.0)
                assert c["k"] == 24
    assert startup["both_served"] > max(fast["both_served"], compact["both_served"])
    for s_ in (FAST, COMPACT):  # startup is the strongest static baseline
        c_ = cmp("both_served", STARTUP, s_)
        assert c_["mean_x"] > c_["mean_y"] and c_["p"] < ALPHA
    assert compact["miss_rate"] > 0.9  # static compact misses almost every deadline
    # the fast profile whenever the tenant is idle
    assert all(c["k"] == 33 for r in RUNS if trace.arm_name(r)[:3] == ("runtime", "nested", "clean")
               for c in r["calls"] if c["demand_gb"] == 0)
    # Fig. 4 (repetition 0): demotions add seconds; a host copy leaves compact-profile peaks
    rep0 = {trace.arm_name(r)[1:3]: r["calls"] for r in RUNS
            if r["rep"] == 0 and trace.arm_name(r)[0] == "runtime" and trace.arm_name(r)[3] == 2}

    def rise(cs):
        return [c for p, c in zip(cs, cs[1:]) if c["demand_gb"] > p["demand_gb"]]
    assert min(c["transition_s"] for c in rise(rep0["upstream", "copy"])) > 1
    for pl in ("upstream", "nested"):
        cs = rep0[pl, "clean"]
        assert max(c["transition_s"] for c in rise(cs)) < 1
        assert max(c["total_s"] for c in cs if c["k"] != 16) < \
            min(c["total_s"] for c in cs if c["k"] == 16)
        assert all(c["demand_gb"] == 11.0 for c in cs if c["k"] == 16)

    up2, up6 = ARMS[rt("upstream", "copy", 2)], ARMS[rt("upstream", "copy", 6)]
    best2, best6 = ARMS[rt("nested", "clean", 2)], ARMS[rt("nested", "clean", 6)]
    # the change-caused misses, and those due to copy back alone, cover the
    # upstream arm's shortfall against startup selection
    assert up2["both_served"] + up2["transition_misses"] / 48 >= startup["both_served"]
    from_copy = up2["transition_misses"] - ARMS[rt("upstream", "clean", 2)]["transition_misses"]
    assert up2["both_served"] + from_copy / 48 >= startup["both_served"]

    # switching's lower mean latency comes from the idle calls
    def lat(arm, idle):
        return statistics.mean(c["total_s"] for r in RUNS if trace.arm_name(r) == arm
                               for c in r["calls"] if (c["demand_gb"] == 0) == idle)
    for L in (2, 6):
        assert lat(rt("nested", "clean", L), True) < lat(STARTUP, True)
        assert lat(rt("nested", "clean", L), False) >= lat(STARTUP, False)
    # at the preset deadline no switching arm serves both on detectably more calls
    for k_ in ARMS:
        if k_[0] in ("runtime", "deadline"):
            c_ = cmp("both_served", k_, STARTUP)
            assert c_["identical"] or c_["p"] >= ALPHA or c_["mean_x"] < c_["mean_y"], k_
    put(out, "UpBothTwo", f(up2["both_served"], 3))
    put(out, "UpBothSix", f(up6["both_served"], 3))
    put(out, "BestBothTwo", f(best2["both_served"], 3))
    put(out, "UpTransMissTwo", eighths(up2["transition_misses"]))
    one_in = 48 / up2["transition_misses"]
    assert abs(one_in - round(one_in)) < 0.1, one_in  # "about one call in N"
    put(out, "UpTransMissOneIn", ["", "one", "two", "three", "four", "five", "six", "seven",
                                  "eight", "nine", "ten"][round(one_in)])
    assert abs(up2["transition_misses"] / 48 - 1 / 9) < 0.005  # "about one call in nine"
    put(out, "UpMissTwo", f(up2["miss_rate"], 3))

    c6 = cmp("both_served", rt("upstream", "copy", 6), STARTUP)
    assert c6["p"] >= ALPHA
    put(out, "UpBothSixP", pval(c6["p"]))
    put(out, "UpBothSixFavour", sum(d < 0 for d in c6["diffs"]))

    # Both corrections against startup selection: no refusals, lower latency,
    # more misses, all p = 2/256 at both churn rates; both served identical in
    # all but one repetition at each churn rate.
    put(out, "BestMissTwo", f(best2["miss_rate"], 3))
    assert f(best2["miss_rate"], 3) == f(best6["miss_rate"], 3)
    for L in (2, 6):
        b = rt("nested", "clean", L)
        assert ARMS[b]["refused_rate"] == 0
        for key in ("miss_rate", "refused_rate", "mean_latency_s"):
            assert cmp(key, b, STARTUP)["p"] == out["_pmin"], (L, key)
        assert ARMS[b]["mean_latency_s"] < startup["mean_latency_s"]
        cb = cmp("both_served", b, STARTUP)
        nz = [d for d in cb["diffs"] if d != 0]
        assert cb["p"] >= ALPHA and len(nz) == 1, (L, cb["diffs"])
        if L == 2:
            put(out, "BestBothTwoSame", 8 - len(nz))
            put(out, "BestBothTwoDiff", abs(calls(nz[0])))
    # Switching's misses fall in the 11 GB phases, where compact missed 93 of 96.
    for L in (2, 6):
        rs = [r for r in RUNS if trace.arm_name(r) == rt("nested", "clean", L)]
        c11 = [c for r in rs for c in r["calls"] if c["demand_gb"] == 11.0]
        missed = sum(not c["met_deadline"] for c in c11)
        assert all(c["k"] == 16 for c in c11)
        assert missed == 93 and len(c11) == 96
        assert sum(not c["met_deadline"] for r in rs for c in r["calls"]) == missed  # every miss of these arms
    put(out, "CompactElevenMissed", missed)
    # the one differing pair differs by the same number of calls at both rates
    sizes = set()
    for L in (2, 6):
        diffs = [d for d in cmp("both_served", rt("nested", "clean", L), STARTUP)["diffs"] if d]
        sizes.add(abs(calls(diffs[0])))
    assert len(sizes) == 1
    host = [c for r in RUNS if trace.arm_name(r)[:3] in (("runtime", "nested", "clean"),
                                                        ("runtime", "upstream", "clean"))
            for c in r["calls"]]
    # with a host copy, every miss is a compact-profile call in an 11 GB phase
    assert all(c["demand_gb"] == 11.0 and c["k"] == 16 for c in host if not c["met_deadline"])
    all11 = [c for r in RUNS for c in r["calls"] if c["demand_gb"] == 11.0 and c["tenant_admitted"]]
    # the compact profile misses almost every 11 GB call
    assert all(c["k"] == 16 for c in all11)
    assert sum(not c["met_deadline"] for c in all11) > 0.9 * len(all11)
    for L in (2, 6):  # near a quarter and three quarters
        for pl in ("nested", "upstream"):
            a_ = ARMS[rt(pl, "clean", L)]
            assert abs(a_["miss_rate"] - 0.25) < 0.01 and abs(a_["both_served"] - 0.75) < 0.01
        # the trade does not depend on placement: evenly spaced with a host copy
        # also gives p = MinP for refusals and misses (the paper prints this p
        # for both corrections)
        b_ = rt("upstream", "clean", L)
        assert ARMS[b_]["refused_rate"] == 0
        assert all(cmp(k_, b_, STARTUP)["p"] == out["_pmin"] for k_ in ("miss_rate", "refused_rate"))
        assert cmp("both_served", b_, STARTUP)["p"] >= ALPHA
    assert abs(startup["both_served"] - 0.75) < 0.01
    put(out, "CompactElevenCalls", len(c11))

    names = [
        (FAST, "static fast ($K{=}33$)"), (COMPACT, "static compact ($K{=}16$)"),
        (STARTUP, "startup selection"),
        (rt("upstream", "copy", 2), "switching, upstream mech."),
        (rt("upstream", "copy", 6), ""),
        (rt("nested", "copy", 2), "switching, nested, copy back"),
        (rt("nested", "copy", 6), ""),
        (rt("upstream", "clean", 2), "switching, evenly sp., host copy"),
        (rt("upstream", "clean", 6), ""),
        (rt("nested", "clean", 2), "switching, both corrections"),
        (rt("nested", "clean", 6), ""),
        (rt("nested", "copy", 2, "deadline"), "deadline-aware, nested"),
        (rt("nested", "copy", 6, "deadline"), ""),
        (rt("upstream", "copy", 2, "deadline"), "deadline-aware, evenly sp."),
        (rt("upstream", "copy", 6, "deadline"), ""),
    ]
    assert len(names) == len(ARMS)
    rows = []
    for arm, label in names:
        a = ARMS[arm]
        rows.append(f"{label} & {arm[3]} & {f(a['miss_rate'], 3)} & {f(a['refused_rate'], 3)} & "
                    f"{f(a['both_served'], 3)} & {f(a['mean_latency_s'])} \\\\")
    put(out, "MainRows", "\n".join(rows))


def ablation(out):
    """Table V and the text on what a change costs inside the trace."""
    cells = {(pl, de, L): ARMS[rt(pl, de, L)] for pl in ("upstream", "nested")
             for de in ("copy", "clean") for L in (2, 6)}
    put(out, "EvenCleanTransMissTwo", eighths(cells["upstream", "clean", 2]["transition_misses"]))
    put(out, "NestCopyTransMissTwo", eighths(cells["nested", "copy", 2]["transition_misses"]))
    put(out, "BestTransMissTwo", eighths(cells["nested", "clean", 2]["transition_misses"]))
    put(out, "NestCopyMissTwo", f(cells["nested", "copy", 2]["miss_rate"], 3))
    put(out, "NestCopyMissSix", f(cells["nested", "copy", 6]["miss_rate"], 3))
    put(out, "NestCopyLatTwo", f(cells["nested", "copy", 2]["mean_latency_s"]))
    put(out, "NestCopyLatSix", f(cells["nested", "copy", 6]["mean_latency_s"]))

    # "in all 8 pairs": the demotion comparison under evenly spaced placement
    dem = out["_family"]["Demotion"][0]
    assert all(d < 0 for d in dem["diffs"])
    nd = cmp("transition_misses", rt("nested", "clean", 2), rt("nested", "copy", 2))
    assert nd["mean_x"] < nd["mean_y"] and nd["p"] < ALPHA
    put(out, "NestDemotionTwoP", pval(nd["p"]))
    # copy back accounts for most change-caused misses
    assert all(cells[pl, "clean", L]["transition_misses"] < cells[pl, "copy", L]["transition_misses"] / 2
               for pl in ("upstream", "nested") for L in (2, 6))
    # at 2 calls per phase under evenly spaced placement, a host copy removes at
    # least 90 percent of them
    assert cells["upstream", "clean", 2]["transition_misses"] <= \
        0.1 * cells["upstream", "copy", 2]["transition_misses"]
    # placement has no detectable effect in any cell; the three cells outside
    # the primary family are stated with their smallest p and largest difference
    other_p, other_diff = [], []
    for de, L in product(("copy", "clean"), (2, 6)):
        c = cmp("transition_misses", rt("nested", de, L), rt("upstream", de, L))
        assert c["identical"] or c["p"] >= ALPHA, (de, L)
        if (de, L) != ("copy", 2):
            other_p.append(1.0 if c["identical"] else c["p"])
            other_diff.append(abs(c["mean_x"] - c["mean_y"]))
    put(out, "PlaceOtherMinP", lo(min(other_p)))
    put(out, "PlaceOtherMaxDiff", hi(max(other_diff)))
    pl = out["_family"]["Placement"][0]
    put(out, "PlaceDiffMin", signed(int(min(pl["diffs"]))))
    put(out, "PlaceDiffMax", signed(int(max(pl["diffs"]))))
    put(out, "PlaceDiffFavourNested", sum(d < 0 for d in pl["diffs"]))
    put(out, "PlaceDiffZero", sum(d == 0 for d in pl["diffs"]))
    # nested placement shortens total change time in all four placement comparisons
    for de, L in product(("copy", "clean"), (2, 6)):
        c = cmp("transition_s", rt("nested", de, L), rt("upstream", de, L))
        assert c["mean_x"] < c["mean_y"] and c["p"] == out["_pmin"], (de, L)
    am = cmp("miss_rate", rt("nested", "copy", 2), rt("upstream", "copy", 2))
    assert am["mean_x"] < am["mean_y"] and am["p"] < ALPHA
    put(out, "PlaceAllMissP", pval(am["p"]))

    # Change durations inside the trace, per mechanism.
    dur = {"copy": [], "clean": []}
    for r in RUNS:
        pol, _, de, _ = trace.arm_name(r)
        if pol in ("runtime", "deadline"):
            dur[de] += [c["transition_s"] for c in r["calls"] if c["switched_from"]]
    put(out, "CleanChangeMin", f(min(dur["clean"])))
    put(out, "CleanChangeMax", f(max(dur["clean"])))
    put(out, "CopyChangeMin", f(min(dur["copy"])))
    put(out, "CopyChangeMax", f(max(dur["copy"])))
    # tenant waits: several seconds with copy back, under half a second with a host copy
    for key, a in cells.items():
        assert (a["tenant_wait_s"] >= 3) if key[1] == "copy" else (a["tenant_wait_s"] < 0.5), key
    # the wait falls with a host copy in every cell
    for pl_, L_ in product(("upstream", "nested"), (2, 6)):
        c_ = cmp("tenant_wait_s", rt(pl_, "clean", L_), rt(pl_, "copy", L_))
        assert c_["mean_x"] < c_["mean_y"] and c_["p"] < ALPHA, (pl_, L_)
    # placement matters much less than demotion at each churn rate: its largest
    # effect is under half of demotion's smallest
    for L_ in (2, 6):
        def tm(pl_, de_):
            return cells[pl_, de_, L_]["transition_misses"]
        assert 2 * max(abs(tm("nested", de_) - tm("upstream", de_)) for de_ in ("copy", "clean")) < \
            min(abs(tm(pl_, "clean") - tm(pl_, "copy")) for pl_ in ("upstream", "nested"))

    labels = {("upstream", "copy"): ("evenly spaced", "copy back"),
              ("nested", "copy"): ("nested", "copy back"),
              ("upstream", "clean"): ("evenly spaced", "host copy"),
              ("nested", "clean"): ("nested", "host copy")}
    rows = []
    for (pl_, de), (a, b) in labels.items():
        six, two = cells[pl_, de, 6], cells[pl_, de, 2]
        rows.append(f"{a} & {b} & {eighths(six['transition_misses'])} / {eighths(two['transition_misses'])} & "
                    f"{f(six['transition_s'], 1)} / {f(two['transition_s'], 1)} & "
                    f"{f(six['tenant_wait_s'])} / {f(two['tenant_wait_s'])} \\\\")
    put(out, "AblationRows", "\n".join(rows))

    # With a host copy every change-caused miss fell on a compact-profile call
    # whose inference alone came within 0.1 s of the deadline.
    d = RUNS[0]["deadline_s"]
    margins = [d - c["inference_s"] for r in RUNS if trace.arm_name(r)[2] == "clean"
               for c in r["calls"] if c["inference_s"] is not None
               and c["inference_s"] <= d < c["total_s"]]
    assert margins
    assert all(c["k"] == 16 for r in RUNS if trace.arm_name(r)[2] == "clean"
               for c in r["calls"] if c["inference_s"] is not None and c["inference_s"] <= d < c["total_s"])
    assert max(margins) < 0.1
    put(out, "CleanMissMargin", "0.1")
    copy_k = [c["k"] for r in RUNS if trace.arm_name(r)[0] == "runtime" and trace.arm_name(r)[2] == "copy"
              for c in r["calls"] if c["inference_s"] is not None and c["inference_s"] <= d < c["total_s"]]
    put(out, "CopyMidMisses", sum(k == 24 for k in copy_k))
    put(out, "CopyAllMisses", len(copy_k))
    assert sum(k == 24 for k in copy_k) > len(copy_k) / 2  # most fell on mid-profile calls


def deadline_policy(out):
    dl2, dl6 = ARMS[rt("nested", "copy", 2, "deadline")], ARMS[rt("nested", "copy", 6, "deadline")]
    # It changes residency only on entering and leaving the 11 GB phases.
    for r in RUNS:
        if trace.arm_name(r)[0] == "deadline":
            cs = r["calls"]
            assert all((a["demand_gb"] == 11.0) != (b["demand_gb"] == 11.0)
                       for a, b in zip(cs, cs[1:]) if a["k"] != b["k"])
    put(out, "DeadlineMissTwo", f(dl2["miss_rate"], 3))
    for L in (2, 6):  # the deadline-aware policy changes less often
        c = cmp("switches", rt("nested", "copy", L, "deadline"), rt("nested", "copy", L))
        assert c["mean_x"] < c["mean_y"] and c["p"] < ALPHA
    # it holds the mid profile when the tenant is idle
    assert all(c["k"] == 24 for r in RUNS if trace.arm_name(r)[0] == "deadline"
               for c in r["calls"] if c["demand_gb"] == 0)
    put(out, "DeadlineMissSix", f(dl6["miss_rate"], 3))
    put(out, "DeadlineLatTwo", f(dl2["mean_latency_s"]))
    put(out, "DeadlineLatSix", f(dl6["mean_latency_s"]))
    put(out, "DeadlineBothTwo", f(dl2["both_served"], 3))
    put(out, "DeadlineBothSix", f(dl6["both_served"], 3))
    c6 = cmp("miss_rate", rt("nested", "copy", 6, "deadline"), rt("nested", "copy", 6))
    assert c6["mean_x"] < c6["mean_y"] and c6["p"] < ALPHA
    put(out, "DeadlineMissSixP", pval(c6["p"]))
    for L in (2, 6):
        c = cmp("mean_latency_s", rt("nested", "copy", L, "deadline"), rt("nested", "copy", L))
        assert c["mean_x"] > c["mean_y"] and c["p"] == out["_pmin"]
    # not detectably more than startup selection at either churn rate, with one p
    # and one count of identical pairs for both (the paper prints each once)
    ps, same = set(), set()
    for L in (2, 6):
        c = cmp("both_served", rt("nested", "copy", L, "deadline"), STARTUP)
        assert c["p"] >= ALPHA
        ps.add(pval(c["p"]))
        same.add(sum(d == 0 for d in c["diffs"]))
    assert len(ps) == 1 and len(same) == 1
    put(out, "DeadlineBothP", ps.pop())
    put(out, "DeadlineBothSame", same.pop())


# The deadlines of Fig. 5, multiples of the mid profile's latency (as in
# experiments/trace/plot.py): each claim below is asserted at every one of them
# in its stated range.
FINE = [round(1.0 + i * 0.005, 3) for i in range(101)]


def sensitivity(out):
    """Rescoring at other deadlines (exploratory)."""
    mid = RUNS[0]["deadline_s"] / 1.15
    # Switching with both corrections against startup selection, at each churn
    # rate: more calls with both served at every grid point from an onset up to
    # 1.50, never detectably fewer, and no detectable difference below the onset.
    nulls, nulls_pairs, win_p = [], [], []
    for L, name in ((2, "Two"), (6, "Six")):
        cb = {m: trace.paired(trace.rescored(RUNS, trace.served, mid * m), "v",
                              rt("nested", "clean", L), STARTUP) for m in FINE}
        sig = [m for m, c in cb.items() if c["p"] is not None and c["p"] < ALPHA]
        onset = min(sig)
        assert sig == [m for m in FINE if m >= onset]
        assert all(cb[m]["mean_x"] > cb[m]["mean_y"] for m in sig)
        put(out, f"BothWin{name}From", f"{round(onset, 3):g}")
        win_p += [cb[m]["p"] for m in sig]
        for m in FINE:
            if m < onset and not cb[m]["identical"]:
                nulls.append(cb[m]["p"])
                nulls_pairs.append(sum(d != 0 for d in cb[m]["diffs"]))
    put(out, "SensNullMinP", lo(min(nulls), 4))
    put(out, "SensNullMaxPairs", max(nulls_pairs))
    put(out, "BothWinPMax", pval(max(win_p)))
    # static compact catches up by 1.50 times
    cs = statistics.mean(trace.served(r, mid * 1.50) for r in RUNS if trace.arm_name(r) == COMPACT)
    bs = statistics.mean(trace.served(r, mid * 1.50) for r in RUNS
                         if trace.arm_name(r) == rt("nested", "clean", 2))
    assert cs >= bs
    for L in (2, 6):  # static compact catches up by 1.50 times at both rates
        assert cs >= statistics.mean(trace.served(r, mid * 1.50) for r in RUNS
                                     if trace.arm_name(r) == rt("nested", "clean", L))
        for m in FINE:  # rescored, evenly spaced with a host copy behaves the same
            c = trace.paired(trace.rescored(RUNS, trace.served, mid * m), "v",
                             rt("upstream", "clean", L), STARTUP)
            if m <= 1.30:
                assert c["identical"] or c["p"] >= ALPHA, (L, m)
            if m >= 1.40:
                assert c["p"] < ALPHA and c["mean_x"] > c["mean_y"], (L, m)
    # Switching with the upstream mechanisms against startup selection, at each
    # churn rate: fewer calls with both served on one range near the preset
    # deadline (p < 0.05 from 1.03 to 1.165 times at 2 calls per phase and from
    # 1.045 to 1.145 at 6, which leaves out 1.15 itself), more on every grid
    # point from an onset up to 1.50 (1.37 at 2, 1.375 at 6), and no detectable
    # difference anywhere else. Range ends are grid values, printed exactly.
    def grid(m):
        return f"{round(m, 3):g}"
    up = {(L, m): trace.paired(trace.rescored(RUNS, trace.served, mid * m), "v",
                               rt("upstream", "copy", L), STARTUP)
          for L in (2, 6) for m in FINE}
    wins_p = []
    for L, name in ((2, "Two"), (6, "Six")):
        sig = {m: up[L, m] for m in FINE if up[L, m]["p"] is not None and up[L, m]["p"] < ALPHA}
        lose = [m for m, c in sig.items() if c["mean_x"] < c["mean_y"]]
        wins = [m for m, c in sig.items() if c["mean_x"] > c["mean_y"]]
        assert len(lose) + len(wins) == len(sig)
        assert lose == [m for m in FINE if min(lose) <= m <= max(lose)]  # one contiguous range
        assert wins == [m for m in FINE if m >= min(wins)]  # every grid point to 1.50
        assert max(lose) < 1.2 < min(wins)
        assert (min(lose) <= 1.15 <= max(lose)) == (L == 2)
        put(out, f"UpLose{name}Lo", grid(min(lose)))
        put(out, f"UpLose{name}Hi", grid(max(lose)))
        put(out, f"UpWin{name}From", grid(min(wins)))
        wins_p += [sig[m]["p"] for m in wins]
    put(out, "UpWinPMax", pval(max(wins_p)))  # stated as the largest p, not a bound
    # Switching with both corrections serves both parties on more calls than
    # either fixed profile at the preset deadline, at both churn rates, in
    # every pair.
    ps = set()
    for L in (2, 6):
        for static in (FAST, COMPACT):
            c = cmp("both_served", rt("nested", "clean", L), static)
            assert c["mean_x"] > c["mean_y"] and all(x > 0 for x in c["diffs"]), (L, static)
            ps.add(c["p"])
    assert len(ps) == 1
    put(out, "FixedBothP", pval(ps.pop()))
    # host-copy arms never miss more than the copy-back arm with the same placement
    for L, pl, m in product((2, 6), ("nested", "upstream"), FINE):
        mean_m = lambda de: statistics.mean(trace.misses(r, mid * m) for r in RUNS  # noqa: E731
                                            if trace.arm_name(r) == rt(pl, de, L))
        assert mean_m("clean") <= mean_m("copy"), (L, pl, m)


def placement_trace(out):
    """Steady latency at equal K in the trace: the price of nesting."""
    pn = trace.price_of_nesting(RUNS)
    assert sorted(pn) == [16, 24, 33] and all(v["n"] == 8 for v in pn.values())
    # detectable only at K=24, where nested placement is slower in all 8 repetitions
    assert [k for k, v in pn.items() if v["p"] < ALPHA] == [24]
    assert all(d > 0 for d in pn[24]["diffs"])
    put(out, "NestPriceSlowPct", f(pn[24]["pct"]))
    put(out, "NestPriceSlowP", pval(pn[24]["p"]))
    # K=16 and 33: no detectable difference, stated with the largest difference
    put(out, "NestPriceMinP", lo(min(pn[k]["p"] for k in (16, 33))))
    put(out, "NestPriceMaxPct", f(max(abs(pn[k]["pct"]) for k in (16, 33))))
    # split by demotion: only copy back shows the K=24 difference; with a host
    # copy no level differs detectably
    pd = {de: trace.price_of_nesting(RUNS, de) for de in ("copy", "clean")}
    assert [k for k, v in pd["copy"].items() if v["p"] < ALPHA] == [24]
    assert all(v["p"] >= ALPHA for v in pd["clean"].values())
    put(out, "NestPriceCopyP", pval(pd["copy"][24]["p"]))
    put(out, "NestPriceCleanMinP", lo(min(v["p"] for v in pd["clean"].values())))
    put(out, "NestPriceCleanMaxPct", f(max(abs(v["pct"]) for v in pd["clean"].values())))
    # at equal K the repetition-averaged median steady inference differs by at
    # most this much in every comparison above (pooled and by demotion)
    put(out, "NestPriceBound", hi(max(abs(v["pct"]) for g in (pn, pd["copy"], pd["clean"])
                                      for v in g.values())))
    excess = trace.stretch_excess(RUNS)
    assert max(excess) < 0.09
    put(out, "StretchMaxPct", "9")
    out["_stretch_max"] = max(excess)


def characterization(out):
    cal = json.loads((DATA / "calibration_3090.json").read_text())["calibration"]
    vram = json.loads((DATA / "vram_per_k_3090.json").read_text())["by_k"]
    ks = sorted(int(k) for k in cal)
    lat = [cal[str(k)]["mean_s"] for k in ks]
    slope = statistics.linear_regression(ks, lat).slope
    assert slope < 0
    put(out, "LatPerLayer", f(-slope))
    assert statistics.correlation(ks, lat) ** 2 > 0.99  # latency falls almost linearly with K
    mk = sorted(int(k) for k in vram)
    mem = [vram[str(k)]["process_used_gb"] for k in mk]
    put(out, "MemPerLayer", f(statistics.linear_regression(mk, mem).slope))
    fit = statistics.linear_regression(mk, mem)
    assert fit.slope > 0  # memory in use rises with K
    # Fig. 2: each latency is the mean of 5 calls
    assert all(len(v["times_s"]) == 5 and abs(v["mean_s"] - statistics.mean(v["times_s"])) < 1e-9
               for v in cal.values())
    # the cap of 35 binds: K=0 memory extrapolated from the fits of memory in use
    # and of peak allocation (the profiler's own K=0 peak is not logged)
    pk = statistics.linear_regression(mk, [vram[str(k)]["peak_alloc_gb"] for k in mk])
    assert (RUNS[0]["total_gb"] - 1 - pk.intercept) / pk.slope > 35
    assert (RUNS[0]["total_gb"] - 1 - fit.intercept) / fit.slope > 35
    put(out, "FastLat", f(cal["33"]["mean_s"]))
    put(out, "CompactLat", f(cal["16"]["mean_s"]))
    put(out, "FastMem", f(vram["33"]["process_used_gb"]))
    put(out, "CompactMem", f(vram["16"]["process_used_gb"]))
    prof = {p["name"]: p for p in json.loads((DATA / "profiles_3090.json").read_text())["profiles"]}
    assert prof["fast"]["latency_s"] == cal["33"]["mean_s"]
    assert prof["compact"]["footprint_gb"] == vram["16"]["process_used_gb"]
    put(out, "CitedUpstreamLatency", CITED_UPSTREAM_LATENCY)
    put(out, "CitedUpstreamK", CITED_UPSTREAM_K)

    # Per clip, the deadline's margin over the mid profile's median steady
    # latency in the trace (calls that changed residency excluded).
    d = RUNS[0]["deadline_s"]
    per_clip = {}
    for r in RUNS:
        for c in r["calls"]:
            if c["k"] == 24 and c["inference_s"] is not None and not c["switched_from"]:
                per_clip.setdefault(r["clip_id"], []).append(c["inference_s"])
    med = {k: statistics.median(v) for k, v in per_clip.items()}
    assert len(med) == 6
    assert max(med, key=med.get).startswith("d497f01b")  # the calibration clip is the slowest
    assert d > max(med.values())  # a positive margin for every clip
    # the slowest clip is the calibration clip
    assert max(med, key=med.get) == \
        json.loads((DATA / "calibration_3090.json").read_text())["clip_id"]
    put(out, "MarginMin", f(d - max(med.values())))
    put(out, "MarginMax", f(d - min(med.values())))
    inf = [c["inference_s"] for r in RUNS for c in r["calls"] if c["inference_s"] is not None]
    put(out, "InfMin", f(min(inf), 1))
    put(out, "InfMax", f(max(inf), 1))


def admission(out):
    recs = json.loads((DATA / "switch_results_3090.json").read_text())
    by = switching.by_pressure(recs)
    assert sorted(by) == [0.0, 4.0, 7.0, 10.0]
    # Same rule as the trace: the mid profile's latency (as profiled for this
    # experiment) times 1.15.
    mids = {r["profile_chosen"]["expected_latency_s"] for r in recs
            if r["profile_chosen"] and r["profile_chosen"]["name"] == "mid"}
    assert len({r["deadline_s"] for r in recs}) == 1 and len(mids) == 1
    assert abs(recs[0]["deadline_s"] - mids.pop() * 1.15) < 1e-6
    assert all(len(r["reps"]) == 8 for r in recs)  # Table II: 8 repetitions
    put(out, "AdmDeadline", f(recs[0]["deadline_s"]))
    rows = []
    for gb, arms in sorted(by.items()):
        s, w = switching.summary(arms["static"]), switching.summary(arms["switching"])
        t = switching.miss_test(arms["static"], arms["switching"])
        # At 7 and 10 GB static fast fails on its first call or at load; its
        # process stops and the worker counts the remaining repetitions as
        # failures, so no paired test applies there.
        stopped = arms["static"]["error"] is not None
        assert stopped == (gb >= 7.0)
        if stopped:  # static fast runs out of memory; startup picks mid at 7 GB, compact at 10 GB
            assert arms["static"]["error"].startswith("OutOfMemoryError")
            assert w["profile"] == {7.0: "mid", 10.0: "compact"}[gb]
        ptxt = "n/a" if stopped else "identical" if t["p"] is None else pval(t["p"])
        rows.append(f"{int(gb)}\\,GB & {f(s['completion'])} / {f(s['miss'])} & "
                    f"{f(w['completion'])} / {f(w['miss'])} & {ptxt} \\\\")
        if gb == 7.0:
            assert arms["static"]["loaded"]
            assert s["completion"] == 0 and w["completion"] == 1 and w["miss"] == 0
        if gb == 10.0:
            assert not arms["static"]["loaded"] and s["completion"] == 0 and w["completion"] == 1
            put(out, "AdmTenMiss", f(w["miss"]))
    put(out, "AdmRows", "\n".join(rows))

    # Upgrading mid-run, nested placement: median call time before and after.
    dyn = json.loads((DATA / "dynamic_results_3090.json").read_text())
    gains, costs = [], []
    for r in dyn:
        if r["policy"] != "adaptive" or r["placement"] != "nested":
            continue
        sw = [c for c in r["calls"] if c["switched_from"]]
        assert len(sw) == 1 and sw[0]["switched_from"] == "compact" and sw[0]["profile"] == "fast"
        i0 = sw[0]["i"]
        before = statistics.median(c["total_s"] for c in r["calls"] if c["i"] < i0)
        after = statistics.median(c["total_s"] for c in r["calls"] if c["i"] > i0)
        gains.append(100 * (before - after) / before)
        costs.append(sw[0]["transition_s"])
    assert len(gains) == 4 and min(gains) > 0
    # four clips
    assert len({r["clip_id"] for r in dyn
                if r["policy"] == "adaptive" and r["placement"] == "nested"}) == 4
    put(out, "UpgradeGainMin", f(min(gains), 1))
    put(out, "UpgradeGainMax", f(max(gains), 1))
    put(out, "UpgradeCostMin", f(min(costs)))
    put(out, "UpgradeCostMax", f(max(costs)))


def placement(out):
    # Upstream is not nested: K=17 to 18 moves 33 layers.
    worst = len(set(upstream_placement(17)) ^ set(upstream_placement(18)))
    assert worst == 33 and len(set(nested_placement(17)) ^ set(nested_placement(18))) == 1
    # the nested rule moves exactly |K' - K| layers for every pair of levels
    assert all(len(set(nested_placement(a)) ^ set(nested_placement(b))) == abs(a - b)
               for a in range(36) for b in range(36))
    put(out, "EvenMovesSeventeen", worst)

    runs = bench_analyze.load_runs()
    matched = {n: d for n, d in runs.items() if "k14" in n or "swapped" in n or "5070ti" in n}
    moves = {n: [v["moves"] for v in bench_analyze.speedups(d).values()] for n, d in matched.items()}
    ref = next(iter(moves.values()))
    assert all(m == ref for m in moves.values())  # matched paths: identical move counts
    assert ref[0] == (124, 8)
    # every speedup above 1: the sessions agree in direction
    assert all(v["x"] > 1 for d in matched.values() for v in bench_analyze.speedups(d).values())
    # the RTX 5070 Ti run measured latency up to K=14; its paths match the
    # --max-k 14 runs (move counts above)
    assert max(int(k) for k in runs["placement_bench_5070ti.json"]["latency"]) == 14
    put(out, "EvenMovesStepOne", ref[0][0])
    put(out, "NestMovesStepOne", ref[0][1])
    put(out, "MovesRowEven", " & ".join(str(m[0]) for m in ref))
    put(out, "MovesRowNest", " & ".join(str(m[1]) for m in ref))
    put(out, "FourNinetyOneUp", f(bench_analyze.speedups(runs["placement_bench_4090_k14.json"])["1"]["x"]))
    put(out, "FourNinetyOneNest", f(bench_analyze.speedups(
        runs["placement_bench_4090_k14_nestedfirst.json"])["1"]["x"]))
    put(out, "FiftySeventyOne", f(bench_analyze.speedups(runs["placement_bench_5070ti.json"])["1"]["x"]))
    # The two runs on other paths, named in the README with their single-level moves.
    assert bench_analyze.speedups(runs["placement_bench_4090.json"])["1"]["moves"] == (48, 8)
    assert bench_analyze.speedups(runs["placement_bench_3090.json"])["1"]["moves"] == (56, 8)
    put(out, "MovesOtherPaths", "48/8 and 56/8")

    corr = json.loads((DATA / "placement_correctness_3090.json").read_text())
    # a fresh run of correctness.py also writes a "meta" record; the rest are K -> clip -> result
    pairs = [v for key, by_clip in corr.items() if key != "meta" for v in by_clip.values()]
    assert all(v["identical"] and v["max_abs_diff"] == 0 for v in pairs)
    put(out, "CorrectPairs", len(pairs))

    sessions = sorted(SESSIONS.glob("s*_first.json")) if SESSIONS.exists() else []
    if len(sessions) < 6:
        for name in ("SpeedupOneUpMean", "SpeedupOneUpSD", "SpeedupOneNestMean",
                     "SpeedupOneNestSD", "SpeedupTwelveMin", "SpeedupTwelveMax",
                     "SessionDriver"):
            put(out, name, "\\pending")
        put(out, "SpeedupRows", "\\multicolumn{5}{c}{\\pending} \\\\")
        return
    by_order = {"upstream": [], "nested": []}
    for p in sessions:
        d = json.loads(p.read_text())
        assert "--skip-latency" in d["meta"]["argv"] and "--max-k" in d["meta"]["argv"]
        assert d["meta"]["gpu"] == "NVIDIA GeForce RTX 3090"
        first = "nested" if "--nested-first" in d["meta"]["argv"] else "upstream"
        assert p.name.endswith(f"{first}_first.json")
        sp = bench_analyze.speedups(d)
        # Table III: five repetitions of each path per process
        assert all(len(v[o]["times"]) == 5 for v in d["transition"].values()
                   for o in ("upstream", "nested"))
        assert [v["moves"] for v in sp.values()] == ref
        by_order[first].append([v["x"] for v in sp.values()])
    assert len(by_order["upstream"]) == 3 and len(by_order["nested"]) == 3
    # the measurement order alternates over the six processes
    assert [p.name.split("_")[1] for p in sessions] == ["upstream", "nested"] * 3
    # The sessions' host, recorded in host.txt with nvidia-smi; the paper prints
    # "PCIe 4.0" for it, so a log from another GPU or link would fail here.
    lines = (SESSIONS / "host.txt").read_text().splitlines()
    gpu = lines[lines.index(next(x for x in lines if x.startswith("name, memory.total"))) + 1]
    name, _, driver, gen, width = [x.strip() for x in gpu.split(",")]
    assert name == "NVIDIA GeForce RTX 3090" and (gen, width) == ("4", "16")
    put(out, "SessionDriver", driver)
    stats = {o: [(statistics.mean(col), statistics.stdev(col)) for col in zip(*v)]
             for o, v in by_order.items()}
    put(out, "SpeedupOneUpMean", f(stats["upstream"][0][0]))
    put(out, "SpeedupOneUpSD", f(stats["upstream"][0][1]))
    put(out, "SpeedupOneNestMean", f(stats["nested"][0][0]))
    put(out, "SpeedupOneNestSD", f(stats["nested"][0][1]))
    twelve = [m for o in stats.values() for m, _ in o[-1:]]
    put(out, "SpeedupTwelveMin", f(min(twelve)))
    # the speedup falls from a single level to twelve
    assert max(twelve) < min(o[0][0] for o in stats.values())
    # every speedup above 1: the sessions agree in direction
    assert all(x > 1 for v in by_order.values() for run in v for x in run)
    put(out, "SpeedupTwelveMax", f(max(twelve)))
    steps = list(bench_analyze.speedups(json.loads(sessions[0].read_text())))
    rows = []
    for i, g in enumerate(steps):
        u, n = stats["upstream"][i], stats["nested"][i]
        rows.append(f"{g} & {ref[i][0]} & {ref[i][1]} & {f(u[0])} ({f(u[1])}) & "
                    f"{f(n[0])} ({f(n[1])}) \\\\")
    put(out, "SpeedupRows", "\n".join(rows))
    out["_sessions"] = by_order


def demotion(out):
    runs = eviction_analyze.load_all()
    table = eviction_analyze.change_table(runs)
    ratios = [row["ratio"] for (pr, de), row in table.items() if de]
    assert min(ratios) > 1  # demotion is the costlier direction
    put(out, "DemoteRatioMin", f(min(ratios), 1))
    put(out, "DemoteRatioMax", f(max(ratios), 1))
    put(out, "HostCopyGB", f(runs["clean", "1"]["host_copy_gb"]))
    # seconds per layer, copy back, demotion and promotion (mean of the two orders)
    per_demote = [statistics.mean(row["cells"][:2]) / de for (pr, de), row in table.items() if de]
    per_promote = [statistics.mean(row["cells"][:2]) / pr for (pr, de), row in table.items() if pr]
    put(out, "DemoteCopyPerLayer", f"{f(min(per_demote))} to {f(max(per_demote))}")
    # copy-back demotion costs more per layer than promotion
    assert min(per_demote) > max(per_promote)
    put(out, "PromotePerLayer", f"{f(min(per_promote))} to {f(max(per_promote))}")
    # promotion: copy back slower than with a host copy in every size and order
    slower = []
    for (pr, de), row in table.items():
        if pr:
            c = row["cells"]
            slower += [100 * (c[0] / c[2] - 1), 100 * (c[1] / c[3] - 1),
                       100 * (statistics.mean(c[:2]) / statistics.mean(c[2:]) - 1)]
    assert min(slower) > 0
    put(out, "PromoteSlowMin", lo(min(slower), 0))
    put(out, "PromoteSlowMax", hi(max(slower), 0))
    for r in runs.values():
        assert r["max_abs_diff_across_k"] == 0
        # four measured cycles of six changes each; eviction.py discards one before them
        assert r["meta"]["args"]["cycles"] == "4"
        assert sorted(collections.Counter(t["cycle"] for t in r["transitions"]).items()) == \
            [(1, 6), (2, 6), (3, 6), (4, 6)]
    put(out, "EvictCycles", "four")
    for o in ("1", "2"):
        a, b = runs["copy", o]["trajectories"], runs["clean", o]["trajectories"]
        assert all(eviction_analyze.maxdiff(a[k], b[k]) == 0 for k in set(a) & set(b))


def contention(out):
    d = json.loads((DATA / "compute_interaction_3090.json").read_text())
    assert d["mps"] and d["meta"]["args"]["duty_cycle"] == "0.7" and d["meta"]["args"]["reps"] == "8"
    assert (d["meta"]["gpu"], d["meta"]["driver_version"], d["meta"]["pcie_link_gen_max"]) == \
        ("NVIDIA GeForce RTX 3090", "570.181", "4")  # the third host, as the paper prints it
    lv = d["levels"]
    # Each repetition times two calls per condition. The first contended call of
    # each repetition ran faster than the second at every level, a gap absent
    # without contention, so the second is the contended measurement.
    gaps, adds = [], {}
    for k, name in (("16", "Sixteen"), ("24", "TwentyFour"), ("33", "ThirtyThree")):
        cont, free = lv[k]["contention_s"], lv[k]["no_contention_s"]
        assert len(cont) == len(free) == 16
        gaps += [b - a for a, b in zip(cont[0::2], cont[1::2])]
        assert all(abs(b - a) < 0.05 for a, b in zip(free[0::2], free[1::2]))
        adds[k] = statistics.median(cont[1::2]) - statistics.median(free)
        assert adds[k] > 0
        put(out, f"ContAdd{name}", f(adds[k]))
    assert len(gaps) == 24 and min(gaps) > 0
    put(out, "ContGapMin", f(min(gaps)))
    put(out, "ContGapMax", f(max(gaps)))
    assert adds["16"] < adds["24"] < adds["33"]  # contention costs more at high residency
    removed = adds["33"] - adds["16"]
    streaming = statistics.median(lv["16"]["no_contention_s"]) - statistics.median(lv["33"]["no_contention_s"])
    assert streaming > removed
    put(out, "ContRemoved", f(removed))
    # Calls are faster on this host than on the trace host: uncontended
    # medians at K=33 on the same clip.
    cal = json.loads((DATA / "calibration_3090.json").read_text())
    assert d["meta"]["args"]["clip_id"] == cal["clip_id"]
    put(out, "ContFreeFast", f(statistics.median(lv["33"]["no_contention_s"])))
    put(out, "CalFastMed", f(statistics.median(cal["calibration"]["33"]["times_s"])))
    assert statistics.median(lv["33"]["no_contention_s"]) < \
        statistics.median(cal["calibration"]["33"]["times_s"])  # faster on this host
    put(out, "StreamAdded", f(streaming))
    fast, slow = lv["33"]["contention_s"][1::2], lv["16"]["contention_s"][1::2]  # fully contended
    assert max(fast) < min(slow)
    assert max(fast) < min(lv["24"]["contention_s"][1::2])  # under contention K=33 also beats K=24
    put(out, "ContFastMin", f(min(fast)))
    put(out, "ContFastMax", f(max(fast)))
    put(out, "ContSlowMin", f(min(slow)))
    put(out, "ContSlowMax", f(max(slow)))
    # Free memory at launch with and without contention (separate runs whose host
    # is not recorded); under contention both policies still chose the fast profile.
    bnd = json.loads((DATA / "compute_boundary_results_3090.json").read_text())
    idle = [r for r in json.loads((DATA / "switch_results_3090.json").read_text())
            if r["pressure_gb"] == 0.0]
    assert all(r["contention"].startswith("steady 70%") for r in bnd)
    assert all(r["profile_chosen"]["name"] == "fast" for r in bnd + idle)
    assert len({r["free_gb_at_start"] for r in bnd}) == 1 and len({r["free_gb_at_start"] for r in idle}) == 1
    put(out, "ContFreeGB", f(bnd[0]["free_gb_at_start"]))
    # contention barely moves free memory
    assert 0 < idle[0]["free_gb_at_start"] - bnd[0]["free_gb_at_start"] < 0.25
    put(out, "NoContFreeGB", f(idle[0]["free_gb_at_start"]))


def keeps_stream(args) -> bool:
    """Whether a rebuild probe's logged arguments carry the previous pipeline's
    prefetch stream over, by the rule in experiments/probes/buffer_placement.py
    (--reuse overrides --reuse-stream; bistability.py never carries one)."""
    mode = args.get("reuse") or "None"
    if mode == "None":
        mode = "all" if args.get("reuse_stream") == "True" else "none"
    return mode in ("all", "stream")


def negative(out):
    # Recursive bisection against the evenly spaced rule on spread, K = 2..33.
    worse = [k for k in range(2, 34) if max_gap(nested_placement(k)) > max_gap(upstream_placement(k))]
    better = [k for k in range(2, 34) if max_gap(nested_placement(k)) < max_gap(upstream_placement(k))]
    assert worse == [3, 5, 6, 7, 9, 10, 18] and better == [11]
    put(out, "BisectWorse", len(worse))
    put(out, "BisectBetter", ["none", "one", "two"][len(better)])
    from experiments.placement import baselines
    mean_spread = lambda order: statistics.mean(  # noqa: E731
        max_gap(sorted(order[:k])) for k in range(2, 34))
    bis = mean_spread(baselines.order_bisection())
    others = [getattr(baselines, n)() for n in dir(baselines)
              if n.startswith("order_") and n not in ("order_bisection", "order_sequential")]
    assert len(others) == 4 and all(mean_spread(o) < bis for o in others)
    assert mean_spread(baselines.order_sequential()) > bis  # so exactly four orders beat it
    put(out, "OrdersBetter", "four")

    # Sequential order against recursive bisection, steady latency, RTX 4090.
    sl = json.loads((DATA / "spread_latency_4090.json").read_text())["by_k"]
    def cost(k):
        s, b = sl[k]["sequential"]["clips"], sl[k]["bisection"]["clips"]
        return statistics.mean(100 * (s[c]["mean"] - b[c]["mean"]) / b[c]["mean"] for c in s)
    assert min(cost("16"), cost("24")) > 0  # sequential is slower at both levels
    assert cost("16") < cost("24")  # printed as K=16 then K=24
    put(out, "SeqCostMin", f(min(cost("16"), cost("24"))))
    put(out, "SeqCostMax", f(max(cost("16"), cost("24"))))

    # Pipeline rebuilds on the second RTX 3090 host: a rebuild is slow when its
    # block runs more than 5 percent above the fastest block of its run. Each
    # run's first build is not counted.
    slow, total, excess = 0, 0, []
    for name in ("rebuild_only_3090.json", "buffer_placement2_3090.json",
                 "stream_identity_3090.json", "iso_events_3090.json"):
        d = json.loads((DATA / name).read_text())
        assert not keeps_stream(d["meta"]["args"])  # each rebuild here draws a new prefetch stream
        meds = [b["median"] for b in d.get("blocks", d.get("rebuilds"))][1:]
        base = min(meds)
        total += len(meds)
        for m in meds:
            if m > 1.05 * base:
                slow += 1
                excess.append(100 * (m / base - 1))
    assert (slow, total) == (14, 50)
    put(out, "RebuildSlow", slow)
    # the largest stretch is below the smallest rebuild penalty
    assert 100 * out["_stretch_max"] < min(excess)
    put(out, "RebuildTotal", total)
    # the same host's probes that carry the previous pipeline's prefetch stream
    # over: none of their rebuilds is slow by the same rule
    reuse_total, reuse_slow = 0, 0
    for name in ("iso_stream_3090.json", "reuse_stream_3090.json"):
        d = json.loads((DATA / name).read_text())
        assert keeps_stream(d["meta"]["args"])  # each rebuild here keeps the previous pipeline's stream
        meds = [b["median"] for b in d["rebuilds"]][1:]
        reuse_total += len(meds)
        reuse_slow += sum(m > 1.05 * min(meds) for m in meds)
    assert reuse_slow == 0
    put(out, "RebuildReuseTotal", reuse_total)
    put(out, "RebuildSlowMin", f(min(excess), 0))
    put(out, "RebuildSlowMax", f(max(excess), 0))
    # which prefetch stream each rebuild drew: eight distinct, two persistently slow
    si = json.loads((DATA / "stream_identity_3090.json").read_text())["rebuilds"]
    by_stream = {}
    for r in si:
        sid = next(b["stream_id"] for b in r["buffers"] if b["hook"] == "vlm_hook")
        by_stream.setdefault(sid, []).append(r["median"])
    fastest = min(m for v in by_stream.values() for m in v)
    slow_streams = [s for s, v in by_stream.items() if all(m > 1.05 * fastest for m in v)]
    mixed = [s for s, v in by_stream.items() if any(m > 1.05 * fastest for m in v)
             and not all(m > 1.05 * fastest for m in v)]
    assert len(si) == 16 and len(by_stream) == 8 and len(slow_streams) == 2 and not mixed
    assert all(len(v) == 2 for v in by_stream.values())
    put(out, "StreamsRebuilds", "sixteen")
    put(out, "StreamsDistinct", "eight")
    put(out, "StreamsSlow", "two")
    r4 = [r["median"] for r in json.loads((DATA / "rebuild_4090.json").read_text())["rebuilds"]]
    put(out, "RebuildFourNinetySpan", f(100 * (max(r4) - min(r4)) / min(r4)))


def provenance(out):
    no_meta = sorted(p.name for p in DATA.glob("*.json")
                     if not (isinstance(json.loads(p.read_text()), dict)
                             and "meta" in json.loads(p.read_text())))
    assert len(no_meta) == 10, no_meta
    for used in ("switch_results_3090.json", "dynamic_results_3090.json",
                 "placement_bench_5070ti.json", "placement_correctness_3090.json",
                 "compute_boundary_results_3090.json"):
        assert used in no_meta
    put(out, "NoHostCount", "Ten")
    # every other file records its host: GPU, driver and PCIe link
    assert all({"gpu", "driver_version", "pcie_link_gen_max"} <= json.loads(p.read_text())["meta"].keys()
               for p in DATA.glob("*.json") if p.name not in no_meta)
    # hosts are told apart by GPU, driver and PCIe generation: the trace host,
    # the second host, four RTX 3090 hosts and one RTX 4090 in all
    def fp(p):
        m = json.loads(p.read_text())["meta"]
        return m["gpu"], m["driver_version"], m["pcie_link_gen_max"]
    metas = {p.name: fp(p) for p in [*DATA.glob("*.json"), *SESSIONS.glob("*.json")] if p.name not in no_meta}
    tfp, second = metas["trace_results_3090.json"], metas["placement_bench_3090new_k14.json"]
    assert all(v == tfp for n, v in metas.items()
               if n.startswith(("calibration_", "vram_per_k_", "eviction_")))
    assert all(v == second for n, v in metas.items() if n.startswith(
        ("placement_bench_3090new", "rebuild_only_", "buffer_placement2_", "stream_identity_", "iso_events_",
         "iso_stream_", "reuse_stream_")))
    assert len({v for v in metas.values() if "3090" in v[0]}) == 4
    assert len({v for v in metas.values() if "4090" in v[0]}) == 1
    assert "4090" in metas["spread_latency_4090.json"][0] and "4090" in metas["rebuild_4090.json"][0]
    # The trace host recorded its hardware in the trace log's meta.
    meta = json.loads((DATA / "trace_results_3090.json").read_text())["meta"]
    # The paper prints "PCIe 3.0 x16" for it; a log from another GPU or link would fail here.
    assert "3090" in meta["gpu"] and (meta["pcie_link_gen_max"], meta["pcie_link_width_max"]) == ("3", "16")
    put(out, "TraceDriver", meta["driver_version"])
    # Time the trace experiment spent in timed calls, for the README.
    runs = json.loads((DATA / "trace_results_3090.json").read_text())["runs"]
    put(out, "TraceHours", f(sum(c["total_s"] or 0 for r in runs for c in r["calls"]) / 3600, 1))


SECTIONS = [design, primary, trace_main, ablation, deadline_policy, sensitivity,
            placement_trace, characterization, admission, placement, demotion,
            contention, negative, provenance]


def main():
    out = {}
    for section in SECTIONS:
        section(out)
    lines = ["% Written by make_numbers.py from data/. Do not edit by hand."]
    for name in sorted(k for k in out if not k.startswith("_")):
        lines.append(f"\\newcommand{{\\{name}}}{{{out[name]}}}")
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {sum(not k.startswith('_') for k in out)} macros to numbers.tex")


if __name__ == "__main__":
    main()
