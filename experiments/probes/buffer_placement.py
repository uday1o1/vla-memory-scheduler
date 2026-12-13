"""Does where the staging buffers land decide the slow state?

Rebuilding the streaming pipeline, while moving no layers and changing no
residency, leaves inference 11 to 13 percent slower for a stretch, and does so
on roughly one rebuild in four (14 of 50 rebuilds, not counting each run's
first build, 22 to 31 percent per run, across data/rebuild_only_3090.json,
buffer_placement2_3090.json, stream_identity_3090.json and
iso_events_3090.json). A residency change is therefore not needed to cause it.
Reconstruction is enough, and reconstruction creates three kinds of object
the hot path uses: two staging buffers on the device, each sized for the
largest streamed layer, through which every prefetched layer passes; a
prefetch stream; and the events that order copies against compute.

None of their identities is determined by the configuration: the buffers'
addresses come from the allocator and the stream from PyTorch's stream pool.
If some are slower to stream through than others, a rebuild is a draw from
that distribution and the outcome persists because the objects persist until
the next rebuild.

This records the address and alignment of both buffers, and the identity and
priority of the prefetch stream, on every rebuild alongside the latency that
follows, and --reuse carries one kind of object, or all of them, over from
the previous pipeline, so each can be compared with the outcome directly. A
correlation identifies the mechanism and points at a fix, since buffers can be
allocated once and reused across residency changes rather than reallocated.
No correlation rules the addresses out and leaves reconstruction doing
something else.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

from scheduler.paths import R1_CONFIG, RESULTS, bootstrap  # noqa: E402

bootstrap()

from alpamayo_memopt import load_config  # noqa: E402
from alpamayo_memopt.models import TriHookPipeline, get_adapter  # noqa: E402
from scheduler.inputs import prepare_inputs_for_clip  # noqa: E402
from scheduler.placement import nested_placement  # noqa: E402
from scheduler.provenance import run_metadata  # noqa: E402

CLIP = "d497f01b-4f68-4c27-9a6c-55872a1d6bd6"
MB = 1024 * 1024


def buffer_facts(pipe) -> list[dict]:
    """Address, size and alignment of each staging buffer this pipeline holds,
    with the prefetch stream of the hook that holds it."""
    facts = []
    seen = set()
    # TriHookPipeline holds three DoubleBufHook instances, named for the
    # three streamed module groups, which share one pair of staging buffers.
    for attr in ("vlm_hook", "vis_hook", "exp_hook"):
        h = getattr(pipe, attr, None)
        if h is None:
            continue
        for b in (getattr(h, "gpu_bufs", None) or []):
            if True:
                if b is None or id(b) in seen:
                    continue
                seen.add(id(b))
                ptr = b.data_ptr()
                st = getattr(h, "prefetch_stream", None)
                facts.append({
                    "hook": attr,
                    # Carrying the stream across rebuilds removed the slow
                    # state (data/iso_stream_3090.json), so record which one
                    # this rebuild got. If the slow state follows particular
                    # stream identities, a pool is cycling and some slots are
                    # slower; if identities are unique every time, it does not.
                    "stream_id": getattr(st, "cuda_stream", None),
                    "stream_hex": hex(getattr(st, "cuda_stream", 0) or 0),
                    "stream_priority": getattr(st, "priority", None),
                    "ptr": ptr,
                    "ptr_hex": hex(ptr),
                    "bytes": b.numel() * b.element_size(),
                    # Largest power of two dividing the address, capped, which
                    # is what "how aligned is it" means in practice.
                    "align_kb": min(1 << 20, (ptr & -ptr)) // 1024,
                    "offset_in_2mb": ptr % (2 * MB),
                })
    return facts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--rebuilds", type=int, default=14)
    p.add_argument("--per-block", type=int, default=5)
    p.add_argument("--reuse", choices=["none", "all", "stream", "events", "bufs"],
                   default=None,
                   help="which of the objects a reconstruction creates to carry "
                        "over from the previous pipeline, to find which one "
                        "holds the cost")
    p.add_argument("--reuse-stream", action="store_true",
                   help="hand each rebuilt pipeline the previous one's staging "
                        "buffers, events and prefetch stream, so it runs on "
                        "none of the ones its construction created. If the "
                        "slowdown stops, those objects are what carries it.")
    p.add_argument("--output", type=Path, default=RESULTS / "buffer_placement.json")
    args = p.parse_args()

    from transformers.utils import logging as _hf
    _hf.set_verbosity_error(); _hf.disable_progress_bar()
    device = "cuda:0"
    torch.cuda.set_device(0)

    config = load_config(R1_CONFIG)
    adapter = get_adapter(config.model.kind)

    class A: pass
    a = A()
    a.model_id = None; a.model_cache_dir = None; a.model_revision = None
    a.attn_implementation = None; a.local_files_only = False
    a.num_traj_samples = adapter.default_num_traj_samples
    a.max_generation_length = adapter.default_max_generation_length

    print("Loading model...")
    loaded = adapter.load(a, config)
    adapter.setup_essentials(loaded, device)
    n_vlm = len(loaded.vlm_layers)
    inputs = prepare_inputs_for_clip(loaded, CLIP, device)

    resident = nested_placement(args.k, n_vlm)
    for i in resident:
        loaded.vlm_layers[i].to(device)
    torch.cuda.synchronize()

    def build():
        return TriHookPipeline(loaded.vlm_layers, loaded.vit_blocks,
                               loaded.expert_layers, list(resident), device=device)

    def run_once(pipe) -> float:
        t0 = time.perf_counter()
        pipe.start_iteration()
        with torch.no_grad():
            adapter.run(loaded, inputs, a)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    results = {"meta": run_metadata(args), "k": args.k, "rebuilds": []}
    print(f"\nK={args.k}, residency never changes, only the pipeline is rebuilt\n")
    print(f"{'#':<4}{'median s':<12}{'buffers':<10}{'stream':<20}"
          f"{'priority':<10}{'first buf ptr'}")

    carried = None
    for r in range(args.rebuilds):
        pipe = build()
        mode = args.reuse or ("all" if args.reuse_stream else "none")
        if mode != "none" and carried is not None:
            # set_bufs exists upstream to share these across modules. Used here
            # to share them across rebuilds instead.
            for attr, saved in carried.items():
                h = getattr(pipe, attr, None)
                if h is None:
                    continue
                # set_bufs leaves the events and stream alone when given None,
                # and the buffers are passed back unchanged when not carried, so
                # each single-object mode carries over exactly one kind of
                # object and "all" carries every kind.
                h.set_bufs(
                    saved["bufs"] if saved["bufs"] else list(h.gpu_bufs),
                    saved["events"],
                    saved["stream"],
                )
        if mode != "none" and carried is None:
            # Capture only what this mode will carry over. Holding a reference
            # to an object the mode does not reuse keeps it alive and changes
            # allocation for every later rebuild, which would be carried into
            # the comparison as if it were the effect being tested.
            carried = {}
            for attr in ("vlm_hook", "vis_hook", "exp_hook"):
                h = getattr(pipe, attr, None)
                if h is None:
                    continue
                carried[attr] = {
                    "bufs": list(getattr(h, "gpu_bufs", None) or [])
                            if mode in ("all", "bufs") else [],
                    "events": list(getattr(h, "compute_done", None) or [])
                              if mode in ("all", "events") else None,
                    "stream": getattr(h, "prefetch_stream", None)
                              if mode in ("all", "stream") else None,
                }
        facts = buffer_facts(pipe)
        for _ in range(3):
            run_once(pipe)
        times = [run_once(pipe) for _ in range(args.per_block)]
        med = statistics.median(times)
        results["rebuilds"].append({
            "rebuild": r + 1, "median": med, "times": times, "buffers": facts,
        })
        f0 = facts[0] if facts else {}
        print(f"{r + 1:<4}{med:<12.3f}{len(facts):<10}"
              f"{f0.get('stream_hex', 'n/a'):<20}"
              f"{str(f0.get('stream_priority')):<10}{f0.get('ptr_hex', 'n/a')}")
        pipe.remove(); del pipe; gc.collect()

    args.output.write_text(json.dumps(results, indent=2))

    meds = [e["median"] for e in results["rebuilds"]]
    lo, hi = min(meds), max(meds)
    mid = (lo + hi) / 2
    fast = [e for e in results["rebuilds"] if e["median"] < mid]
    slow = [e for e in results["rebuilds"] if e["median"] >= mid]

    print(f"\n=== {len(fast)} fast, {len(slow)} slow, spread "
          f"{100 * (hi - lo) / lo:.2f}% ===")
    if not slow or not fast or not results["rebuilds"][0]["buffers"]:
        print("  Only one cluster appeared, or no buffers were visible, so the")
        print("  addresses cannot be compared against the outcome this time.")
    else:
        def summarize(group, label):
            aligns = [b["align_kb"] for e in group for b in e["buffers"]]
            offs = [b["offset_in_2mb"] for e in group for b in e["buffers"]]
            print(f"  {label:<6} median latency {statistics.median(e['median'] for e in group):.3f}s")
            print(f"         alignment KB      {sorted(set(aligns))}")
            print(f"         offset in 2MB     {sorted(set(offs))[:6]}")
        summarize(fast, "fast")
        summarize(slow, "slow")
        fs = {b.get("stream_id") for e in fast for b in e["buffers"]}
        ss = {b.get("stream_id") for e in slow for b in e["buffers"]}
        print()
        print(f"  distinct streams seen  fast {len(fs)}  slow {len(ss)}  shared {len(fs & ss)}")
        if fs & ss:
            print("  The same stream identity appears in both groups, so which stream")
            print("  a rebuild gets does not decide the outcome.")
        elif len(fs | ss) == len(fast) + len(slow):
            print("  Every rebuild received a distinct stream, so no stream was drawn")
            print("  twice in this run and identity carries no information here.")
        else:
            print("  Fast and slow rebuilds drew disjoint sets of streams, so which")
            print("  stream a rebuild receives is what separates them.")
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
