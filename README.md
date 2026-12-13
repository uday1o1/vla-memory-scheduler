# Residency Scheduling for Oversized Vision-Language-Action Models

**Course:** CMPE 249, Intelligent Autonomous Systems, Fall 2026, Prof. Kaikai Liu
**Team:** Uday Arora
**Track:** Deployment Track

**Paper:** [paper/main.pdf](paper/main.pdf) · **Video:** PENDING_VIDEO

## In brief

- **Problem.** NVIDIA's Alpamayo-R1-10B driving model has 22GB of weights. `oom-free-alpamayo`, the published system this project builds on (called upstream below), runs it on GPUs with 12 and 16GB of memory: it keeps some of its 36 language-model layers on the GPU and streams the rest from host memory on every call. How many layers stay on the GPU, the residency level K, is fixed once, offline. When a second process on the same GPU (a tenant) needs memory, a fixed K either refuses the tenant or, if chosen small enough for it, runs slowly all the time.
- **Question.** Does switching at runtime among three pre-measured residency levels serve both the model and a tenant whose memory demand changes better than a static choice, and does the cost of changing residency cause deadline misses that a static choice avoids?
- **Main result.** In 120 runs of 48 calls on an RTX 3090, at the preset deadline every static choice fails one party: the upstream choice refuses the tenant on 0.625 of calls and the smallest profile (K=16) misses 0.940 of deadlines. Built from the upstream system's own mechanisms, switching at 2 calls per phase serves both parties (deadline met and tenant admitted) at the preset deadline on fewer calls than choosing once at startup, 0.651 against 0.750 (Holm-adjusted p=0.047), because residency changes cause 5.375 misses per 48-call run; at 6 calls per phase the difference is not detectable, and with more slack in the deadline the order reverses (exploratory rescoring, paper Fig. 5). At the preset deadline and 2 calls per phase, keeping a pinned host copy of the layers cuts those to 0.25 per run (Holm-adjusted p=0.039), whereas nested placement, which provably moves the fewest layers, does not detectably reduce them. Switching never refuses the tenant; with both corrections it serves both on 0.758 of calls at the preset deadline, not detectably different from startup selection: it trades refusals for misses.
- **Reproduce without a GPU.** With Python 3.12 or later, `pip install -r requirements.txt`, then `python experiments/trace/analyze.py` recomputes the primary experiment's tables and its unadjusted tests from the experiment logs in `data/` (the Holm adjustment of Table I is applied in `paper/make_numbers.py`), and `bash paper/build.sh` regenerates every number and figure in the paper and the paper itself.

![Tenant demand and per-call latency for one repetition](figures/trace_timeline_L2.svg)

One repetition at 2 calls per phase: the tenant's demand (top) and each call's latency including the residency change before it (bottom), against the 13.80s deadline. Under the upstream mechanisms, demotions add seconds to the calls after a rise in demand; with a host copy those added seconds almost vanish, and the peaks that remain are calls on the compact profile in the 11GB phases. Startup selection, not shown, holds the mid profile (K=24) throughout and refuses the tenant in the 11GB phases.

## Paper

`paper/main.pdf` is the paper, in IEEE conference format. Every result number in it is a macro that `paper/make_numbers.py` computes from the experiment logs in `data/`, with assertions on most claims the text makes about them (a count, a direction, a significance threshold), so a changed log regenerates the number and fails the build where it breaks an asserted claim. `paper/check_paper.py` then refuses a raster image, an unembedded font, an undefined reference, and any number typed into the prose outside inline math unless it is an allow-listed design or setup constant or a GPU, driver or PCIe identifier.

```
bash paper/build.sh            # numbers, figures, PDF, checks (needs tectonic and poppler)
bash paper/build.sh --final    # also refuses pending values and an unset video link
```

| in the paper | content | script | experiment log in `data/` |
|---|---|---|---|
| Fig. 1 | system architecture | `paper/figures/architecture.tex` (TikZ) | none |
| Table I | primary family of five comparisons, Holm-corrected | `paper/make_numbers.py`, using `experiments/trace/analyze.py` | `trace_results_3090.json` |
| Fig. 2 | latency and GPU memory by residency level | `experiments/characterize/plot.py` | `calibration_3090.json`, `vram_per_k_3090.json`, `profiles_3090.json` |
| Table II | pressure held before launch | `paper/make_numbers.py`, using `experiments/switching/analyze.py` | `switch_results_3090.json` |
| Table III, Fig. 3a | transition cost, nested against evenly spaced placement | `paper/make_numbers.py` (Table III) and `experiments/placement/plot.py` (Fig. 3a), both using `experiments/placement/bench_analyze.py` | `transition_sessions_3090/`; single sessions `placement_bench_3090new_*.json`, `placement_bench_4090_k14*.json`, `placement_bench_5070ti.json` |
| Fig. 3b | demotion, copy back against a host copy | `experiments/placement/eviction_analyze.py`, `experiments/placement/plot.py` | `eviction_*_3090.json` |
| Table IV | every policy at the preset deadline | `paper/make_numbers.py`, using `experiments/trace/analyze.py` | `trace_results_3090.json` |
| Fig. 4 | one repetition, call by call | `experiments/trace/plot.py` | `trace_results_3090.json` |
| Table V | two-by-two ablation of the residency change | `paper/make_numbers.py`, using `experiments/trace/analyze.py` | `trace_results_3090.json` |
| Fig. 5 | rescoring against other deadlines | `experiments/trace/plot.py`; its tests `paper/make_numbers.py`, using `experiments/trace/analyze.py` | `trace_results_3090.json` |
| Sections IV-C, IV-D | upgrading mid-run; demotion and promotion cost per layer; output equivalence; steady latency at equal K | `paper/make_numbers.py`, using `experiments/placement/eviction_analyze.py` and `experiments/trace/analyze.py` | `dynamic_results_3090.json`; `eviction_*_3090.json`; `placement_correctness_3090.json`; `trace_results_3090.json` |
| Section V | failure modes, compute contention, the nested order, pipeline rebuilds, limitations | `paper/make_numbers.py`, using `scheduler/placement.py`, `experiments/placement/baselines.py`, `experiments/placement/eviction_analyze.py`, `experiments/switching/analyze.py` and `experiments/trace/analyze.py` | `trace_results_3090.json`; `compute_interaction_3090.json`, `calibration_3090.json`, `compute_boundary_results_3090.json`, `switch_results_3090.json`; `spread_latency_4090.json`; `rebuild_only_3090.json`, `buffer_placement2_3090.json`, `stream_identity_3090.json`, `iso_events_3090.json`, `iso_stream_3090.json`, `reuse_stream_3090.json`, `rebuild_4090.json`; `eviction_clean_nested_3090.json` (host copy size) and every file in `data/` (files without `meta`) |

## Terms

- **Residency level K**: the number of the 36 language-model layers kept on the GPU; the rest are copied in from host memory during each call.
- **Profile**: a residency level whose latency and GPU memory footprint were measured in advance. Three are used: fast (K=33), mid (K=24) and compact (K=16).
- **Promotion / demotion**: making a layer resident on the GPU / removing it from the GPU.
- **Pinned memory**: page-locked host memory, which the GPU can copy from directly and which the operating system cannot page out.
- **Host copy**: a pinned copy of all 36 language-model layers, resident ones included, kept in host memory, so that demotion only frees GPU memory instead of copying the layer back.
- **Nested placement**: an order of layers in which the layers resident at a level K are always a subset of those resident at K+1, so a change of level moves only as many layers as the level changes by. Upstream instead spaces resident layers evenly.
- **Copy back**: demotion through the upstream streaming path, which copies the layer from the GPU to host memory and pins it there.
- **The upstream mechanisms**: a residency change built from the upstream system's own mechanisms, evenly spaced placement and copy back. Upstream itself fixes residency at startup and never changes it.
- **Pipeline**: upstream's double-buffered prefetch, which copies each streamed layer into one of two GPU buffers on a separate CUDA stream (the prefetch stream) while the previous layer computes; it is rebuilt at every residency change.
- **Churn rate**: how often the tenant's demand changes, given as calls per phase (2 or 6) of its demand pattern.
- **Startup selection**: choosing the fastest profile that fits once, at launch, and keeping it for the whole run; in the trace experiment it chooses from the memory the tenant leaves at the first call.
- **Spread**: the longest run of consecutive non-resident layers at a residency level.
- **Log labels**: in `data/` and the analysis output, placement `upstream` is the evenly spaced rule, demotion `copy` is copy back and `clean` is the host copy, and policies `runtime` and `deadline` are runtime switching and the deadline-aware policy.
- **GB**: `2**30` bytes for every memory size measured or reported in this repository, as PyTorch reports them; the model's 22GB is the decimal size of its weight files.

## Planning documents

- `literature-survey.md`: survey of related systems
- `proposal.md`: problem formulation, technical approach, device and maintainer
- `novelty-feasibility-audit.md`: novelty and feasibility audit

These planning documents are not revised to match the results; where their numbers or conclusions differ from the results here, the results and `data/` are authoritative.

## Repository layout

```
scheduler/                  importable library, shared by every experiment
  paths.py                  resolves the repo, the upstream clone, and the results directory
  placement.py              nested residency placement via recursive bisection
  profiles.py               pre-profiled residency configurations and the switching rule
  policy.py                 continuous-K controller driven by latency drift (contention/run.py)
  contention.py             competing GPU workload generator
  inputs.py                 driving-clip input preparation
  memory.py                 VRAM accounting and a competing allocator
  residency.py              changing the resident set, with copy or clean (host copy) demotion
  trace.py                  a co-located tenant's changing demand, and the policies
  provenance.py             hardware and invocation, recorded into the meta of results produced with it

experiments/
  characterize/             latency and footprint per residency level, and Fig. 2
  placement/                move-optimality, transition and demotion cost, output equivalence, and Fig. 3
  switching/                static residency against startup selection, pressure before launch
  dynamic/                  whether upgrading residency repays its own cost
  contention/               compute-contention boundary and interaction
  trace/                    static against switching under a changing tenant demand, and Figs. 4 and 5
  colocation/               two tenants sharing one GPU
  probes/                   bounded investigations that settled a design question

paper/                      the paper: main.tex, refs.bib, the TikZ diagram, make_numbers.py, build.sh
data/                       experiment logs, one JSON per experiment invocation (the trace file holds
                            all 120 runs, three of them rerun in place by run.py --rerun-failed),
                            named with the GPU it ran on;
                            transition_sessions_3090/ holds the six fresh-process transition runs and their host
figures/                    every plot as PDF and SVG (the paper uses four of the PDFs, this page
                            shows the SVGs), and
                            trace_demo_L2.mp4, an animation of one repetition (trace/plot.py --animate)
setup/setup_instance.sh     one-command GPU instance setup, upstream checked out at a fixed commit
setup/reproduce.sh          re-runs the core and placement measurements behind data/, resumable
```

## Training, evaluation and inference

This is a deployment project: no model is trained or fine-tuned. The pretrained Alpamayo-R1-10B runs unchanged; what changes is which of its layers live on the GPU.

- **Inference** is one call of Alpamayo-R1-10B on a driving clip through upstream's streaming pipeline, with the residency scheduler in `scheduler/` deciding which layers stay on the GPU. It needs a CUDA GPU, the environment `setup/setup_instance.sh` builds, and access to the gated dataset `nvidia/PhysicalAI-Autonomous-Vehicles`, the source of the driving clips; the model itself is not gated. For example, `VLA_RESULTS=results python experiments/characterize/calibrate.py --k-values 24 --reps 1` times calls at K=24.
- **Evaluation** is the set of measurements (characterization, the trace experiment, the placement and demotion benchmarks, compute contention) and the analyses of their logs, which need no GPU.
- **Experiment logs.** `data/` holds one JSON per experiment invocation (the trace file also holds the three runs repeated in place by `run.py --rerun-failed`), most with a record per call or per measurement. A trace call records the tenant's demand, the model's memory budget, the profile and K, the number of layers promoted and demoted, the transition and inference time, whether the deadline was met, and whether and after how long the tenant was admitted. Where recorded, a `meta` block gives the GPU, driver, PCIe link, software versions and exact invocation.

## Results

The paper gives the full results with their statistics; this is a summary.

**The residency trade-off.** Latency falls almost linearly with resident layers, by 0.60s per layer, while GPU memory in use rises by 0.35GB per layer. The fast profile (K=33, what the upstream rule picks on a 24GB card) takes 6.73s per call in 16.68GB; the compact profile (K=16) takes 16.72s in 10.78GB. The deadline is the mid profile's latency times 1.15, 13.80s.

![Latency and GPU memory by residency level](figures/residency_tradeoff.svg)

**Static residency against switching, under a changing tenant.** The primary experiment. A second process holds GPU memory following a pattern of 8, 11, 8, 0, 8, 0, 11 and 0 GB over 48 calls, each phase lasting 6 calls (one pass of the pattern) or 2 calls (three passes). Before each call the switching policy is given the memory the tenant leaves it (total memory minus the tenant's demand minus a 1GB margin) and takes the fastest profile that fits. Eight repetitions over six clips, arm order shuffled, paired by repetition; two-sided Wilcoxon signed-rank tests with scipy's default method (1.15 or later), which at eight pairs enumerates every sign assignment when differences tie or are zero. Means over 8 repetitions at the preset 13.80s deadline:

| policy | calls per phase | miss rate | tenant refused | both served | mean latency (s) |
|---|---|---|---|---|---|
| static fast (K=33, the upstream choice) | 6 | 0.000 | 0.625 | 0.375 | 6.72 |
| static compact (K=16, sized for the largest demand) | 6 | 0.940 | 0.000 | 0.060 | 15.47 |
| startup selection | 6 | 0.000 | 0.250 | 0.750 | 11.34 |
| switching, upstream mechanisms | 2 | 0.349 | 0.000 | 0.651 | 11.93 |
| | 6 | 0.263 | 0.000 | 0.737 | 11.04 |
| switching, nested placement, copy back | 2 | 0.315 | 0.000 | 0.685 | 11.63 |
| | 6 | 0.260 | 0.000 | 0.740 | 10.96 |
| switching, evenly spaced placement, host copy | 2 | 0.245 | 0.000 | 0.755 | 10.89 |
| | 6 | 0.242 | 0.000 | 0.758 | 10.73 |
| switching, nested placement and host copy | 2 | 0.242 | 0.000 | 0.758 | 10.89 |
| | 6 | 0.242 | 0.000 | 0.758 | 10.72 |
| deadline-aware, nested placement, copy back | 2 | 0.232 | 0.000 | 0.768 | 12.78 |
| | 6 | 0.240 | 0.000 | 0.760 | 12.53 |
| deadline-aware, evenly spaced placement, copy back | 2 | 0.271 | 0.000 | 0.729 | 13.13 |
| | 6 | 0.245 | 0.000 | 0.755 | 12.64 |

"Both served" is the share of calls on which the model met its deadline and the tenant was admitted; miss rate alone rewards refusing the tenant, so both are reported. The static and startup arms never change residency, and both churn rates put the same number of calls at each demand level, so the churn rate cannot affect them; they ran at 6 calls per phase.

**Where the cost of a change lies.** A two-by-two of placement and demotion under the runtime switching policy. Each cell gives 6 / 2 calls per phase at the preset deadline; misses and change seconds are means over 8 repetitions, tenant wait the median over repetitions of each run's median wait after a rise in demand:

| placement | demotion | misses caused by a change, per run | change seconds per run | tenant wait (median, s) |
|---|---|---|---|---|
| evenly spaced | copy back (upstream mechanisms) | 1.125 / 5.375 | 19.7 / 62.2 | 5.60 / 3.88 |
| nested | copy back | 1.125 / 4.375 | 15.2 / 48.0 | 4.19 / 3.11 |
| evenly spaced | host copy | 0.25 / 0.25 | 3.8 / 11.9 | 0.44 / 0.44 |
| nested | host copy | 0 / 0.375 | 3.3 / 10.6 | 0.40 / 0.36 |

At the preset deadline and 2 calls per phase, copy-back demotion accounts for most of the cost. Keeping a host copy makes demotion 8.9 to 13.9 times cheaper on the trace host with nested placement, at the price of 12.94GB of pinned host memory, and outputs stay bit-identical on the clip measured. Nested placement moves the fewest layers any rule can: over the eight single-level changes of the placement benchmark's first path the evenly spaced rule moves 124 layers where the nested rule moves 8, and from K=17 to K=18 alone it moves 33. The benchmark's six paths start at K=11 and take eight steps of a nominal 1, 2, 3, 5, 8 or 12 levels, clamped to K from 2 to 14. Over six fresh processes on the fourth RTX 3090 host, with copy-back demotion, a single-level change is on average 15.32 times faster with nested placement when evenly spaced placement is measured first and 13.14 times when nested placement is, falling to 1.51 to 1.70 times on the path of nominal step 12. Yet in the trace, at the preset deadline, nested placement does not detectably change how many misses a change causes (paper Table I).

![The cost of a residency change: placement and demotion](figures/change_cost.svg)

![Misses caused by a residency change, per arm](figures/trace_transition_misses.svg)

**Dependence on the deadline (exploratory).** Only the deadline-aware policy reads the deadline, so the recorded calls of every other arm can be rescored against other deadlines, from 1.00 to 1.50 times the mid profile's latency in steps of 0.005. Switching with both corrections and startup selection do not differ detectably on calls with both served below 1.38 times the mid profile's latency at 2 calls per phase and 1.375 at 6 (p ≥ 0.0625, or identical); from there to 1.50 times switching serves both on more calls (largest p 0.031). Switching with the upstream mechanisms serves both on fewer calls than startup selection only near the preset deadline (p<0.05 from 1.03 to 1.165 times at 2 calls per phase and from 1.045 to 1.145 at 6, a range that leaves out the preset 1.15) and on more calls from 1.37 times at 2 calls per phase and from 1.375 at 6 (largest p 0.031).

![Calls with both served against the deadline](figures/trace_deadline_sensitivity.svg)

**Negative results and boundaries.**

- **Lowering residency did not offset compute contention.** On the third RTX 3090 host, a process running a matrix-multiply kernel at a 70 percent duty cycle through CUDA MPS raises the median call time by 2.82, 3.43 and 3.77s at K=16, 24 and 33 on fully contended calls; lowering residency from 33 to 16 removes 0.95s of that but adds 4.65s of streaming, so under the load tested the fast profile stays fastest and lowering residency does not offset contention.
- **The nested order is not the best one.** Recursive bisection spreads resident layers worse than the evenly spaced rule at 7 of the 32 levels from K=2 to 33, and four of the five other nested orders tested have a smaller mean spread; a sequential order was 1.99 and 2.25 percent slower at K=16 and 24 in one session, measured in one order, on an RTX 4090.
- **Pipeline rebuilds can carry an intermittent penalty.** On the second RTX 3090 host, 14 of 50 rebuilds with residency unchanged that drew a new prefetch stream left inference 11 to 13 percent slower until the next rebuild, and none of 26 that carried the previous pipeline's stream over did; the penalty follows the prefetch stream each rebuild draws from PyTorch's stream pool. The same probe on an RTX 4090 spanned 0.22 percent.
- **Upgrading mid-run repays its cost.** When the memory is released partway through a run, upgrading from the compact to the fast profile cuts the median call time by 52.4 to 58.8 percent on four clips, for a one-time change of 0.59 to 0.60s with nested placement.

## Limitations

- **Sample size and statistics.** Each policy ran 8 repetitions over six clips, paired by repetition. With eight pairs the smallest attainable p is 0.0078, so only large, consistent effects are detectable. The five comparisons of the primary family (paper Table I) are Holm-corrected; every other test is secondary (exploratory where the deadline is rescored) and uncorrected. The family was named after the data were in, and its headline comparison, at 2 calls per phase, passes the correction narrowly (adjusted p=0.047) and is not detectable at 6 calls per phase.
- **Designed tenant.** The tenant's demand pattern is designed, and the headline rates follow from it: the 11GB phases are a quarter of calls and hold every miss of switching with both corrections (0.242 of calls), and the tenant asks for memory in five of eight phases, which sets static fast's refusal rate of 0.625. The tenant only holds memory and computes nothing.
- **Informed policy.** In the trace experiment the switching policy is told the tenant's demand before each call; it does not measure free memory. Startup selection is likewise given the demand, at the first call only, and its result depends on the trace opening in an 8GB phase: opened in an idle phase it would hold the fast profile and refuse the tenant as static fast does. Static compact is sized for the largest demand.
- **Profiles and deadline from one clip.** The profiles and the deadline were measured on one clip, the slowest of the six at the mid profile, so the deadline's margin over that profile's steady latency ranged from 1.46 to 3.47s by clip.
- **Emulated pressure, one host.** Memory pressure is emulated by the tenant on a 24GB card rather than given by a smaller card, and the trace experiment ran on one RTX 3090 host. Latency and demotion cost depend on the host, so profiles must be measured on each machine, which `build_profiles.py` does.
- **Host memory.** Keeping a host copy pins 12.94GB of host memory for the life of the process.
- **Not real time.** At 6.4 to 17.7s of inference per call in the trace, the model is far from a driving control rate; the deadline is relative to the model's own latency, so the results concern residency mechanics on a shared GPU, not real-time control.
- **Clocks and measurement order.** GPU clocks were not locked (setup passes `--no-lock-clock`, since clock locking needs privileges a container usually lacks). These comparisons were measured in one order only: the RTX 5070 Ti transition run, the K=16, 24 and 33 placement latency in `placement_bench_3090.json` and `placement_bench_4090.json`, the spread and latency run, the end-to-end alternating workload, the nested against evenly spaced latencies after the mid-run upgrade, and the K=33 contention runs in `compute_contention_3090.json`.
- **Published latency.** The upstream paper reports 4.09s per call on an RTX 5070 Ti with 28 resident layers and clocks locked. The RTX 5070 Ti run here used at most 14 resident layers with clocks unlocked, so the system was set up and measured on these hosts rather than that figure reproduced.

## Reproducing

Every experiment is a standalone script run from the repository root. The analysis scripts locate `data/` from their own file location, so they also run from any other directory; an `--animate` output path is taken relative to the current directory.

**Without a GPU.** The placement results are combinatorial and the statistics run against the logs committed in `data/`, so both reproduce on any machine with Python 3.12 or later (the pinned numpy and scipy require it):

```
pip install -r requirements.txt
python scheduler/placement.py              # nesting, spread and move counts
python experiments/placement/theory.py     # move-optimality and the ablation
python experiments/switching/analyze.py    # static against startup selection
python experiments/contention/analyze.py   # the compute-contention boundary
python scheduler/trace.py                  # the trace and policies discriminate
python experiments/trace/simulate.py       # design check from committed costs
python experiments/trace/analyze.py        # the trace experiment
python experiments/placement/eviction_analyze.py   # the demotion table
python experiments/placement/bench_analyze.py      # transition speedup, latency parity
python experiments/characterize/plot.py    # Fig. 2   (figures/*.pdf and *.svg)
python experiments/placement/plot.py       # Fig. 3
python experiments/trace/plot.py           # Figs. 4 and 5, and the per-arm bar chart
python experiments/trace/plot.py --animate figures/trace_demo_L2.mp4   # needs ffmpeg
python paper/make_numbers.py               # every result number in the paper, with its assertions
bash paper/build.sh                        # all of the above for the paper, then the PDF; needs tectonic and poppler
```

The upstream placement rule is reproduced in `scheduler/placement.py`, so comparisons against it need neither the upstream package nor a GPU; its self-check confirms the reproduction matches the original at every residency level whenever the original is installed.

**With a GPU.** One command re-runs these measurements with the arguments that produced the committed data, the core stage in its original order:

```
bash setup/reproduce.sh            # characterization, demotion, trace experiment, compute contention
bash setup/reproduce.sh placement  # transition cost, parity, equivalence, end-to-end cost, spread
```

It installs everything first (`setup/setup_instance.sh`), writes to `results/` so the committed `data/` is never overwritten, resumes at the first unfinished stage after an interruption, and prints the analysis commands to run on its output when it finishes. Both upstream repositories are checked out at fixed commits (oom-free-alpamayo `b724a08`, alpamayo `11a0e01`). The trace experiment is the long stage, about 18.5 hours of timed calls.

| requirement | why |
|---|---|
| NVIDIA GPU with 24GB (the trace host was an RTX 3090, driver 565.57.01) | the fast profile reaches K=33, and the trace experiment's tenant demands are sized for a 24GB card; it refuses to start on a card where its design cannot separate the policies |
| Python 3.12 | `alpamayo_r1` declares `requires-python ==3.12.*` |
| enough host memory for the model's weights (22GB decimal on disk), plus 12.94GB (GB as defined in Terms) pinned with a host copy | keeping a host copy pins all 36 language-model layers in host memory |
| disk for 22GB of weights plus the environment | Alpamayo-R1-10B is downloaded once, into the default Hugging Face cache |
| Hugging Face access to the gated dataset, and a read token | the driving clips come from a gated dataset |

**What should reproduce, and how closely.** Move counts, spread and the placement theory are combinatorial and reproduce exactly. On RTX 3090 cards, outputs were bit-identical across the three profiles and both demotion mechanisms on the clip measured on the trace host (`eviction_*_3090.json`) and across placements in the nine clip and residency pairs tested (`placement_correctness_3090.json`, host not recorded). Absolute latency and the cost of copy-back demotion depend on the host (the RTX 3090 hosts here differ in PCIe generation and driver), so the number of misses copy-back demotion causes in the trace will move with the host, and with it whether switching with the upstream mechanisms serves both parties on fewer calls than startup selection; the direction of the other comparisons reported as detectable should not. On a different GPU the profiles must be measured again, which the script does: `build_profiles.py` writes a profile file for the machine in use and refuses a profile set in which all or none of the profiles meet the deadline.

**Hosts.** The files that record their host come from four RTX 3090 hosts and an RTX 4090; the RTX 5070 Ti run and the other files marked * below do not record theirs. The trace host (RTX 3090, driver 565.57.01, PCIe 3.0 x16) produced the characterization (`calibration_3090.json`, `vram_per_k_3090.json` and `profiles_3090.json`, built from those two), the demotion runs and the trace experiment. A second RTX 3090 (driver 580.178.04, PCIe 3.0) produced the pipeline-rebuild probes, the single-session RTX 3090 placement runs at `--max-k 14` and `adaptive_cost_3090.json`. A third RTX 3090 (driver 570.181, PCIe 4.0) produced `compute_interaction_3090.json`, with CUDA MPS running, as the file records. A fourth RTX 3090 (driver 595.99.02, PCIe 4.0 x16) produced the six transition sessions; `data/transition_sessions_3090/host.txt` records it. The RTX 4090 runs that record their host used driver 570.144 and PCIe 4.0.

**Where each result comes from.** Result files record the GPU, driver, PCIe link and exact invocation that produced them under `meta`, except the ten files marked * below, whose host is not recorded. `calibration_3090.json` carries hardware fields copied from `vram_per_k_3090.json`, measured in the same session, as its `meta.note` states. `scheduler/provenance.py` also records the commits of this repository and both upstream repositories; among the committed files, `compute_interaction_3090.json` and the six transition sessions carry them.

| result | data | produced by | recomputed by, no GPU |
|---|---|---|---|
| static against switching, changing tenant; the two-by-two; deadline sensitivity | `trace_results_3090.json` (three runs repeated after a harness fault carry `rerun_of_error`), `trace_pilot_3090.json` | `experiments/trace/run.py` | `experiments/trace/analyze.py`, `plot.py` |
| residency trade-off, profiles | `calibration_3090.json`, `vram_per_k_3090.json`, `profiles_3090.json`* | `experiments/characterize/` | `experiments/characterize/plot.py`, `paper/make_numbers.py` |
| demotion, host copy kept | `eviction_{copy,clean}_nested{,_order2}_3090.json` | `experiments/placement/eviction.py` | `experiments/placement/eviction_analyze.py` |
| static against startup selection, pressure before launch | `switch_results_3090.json`* | `experiments/switching/run.py` | `experiments/switching/analyze.py` |
| upgrading mid-run | `dynamic_results_3090.json`* | `experiments/dynamic/run.py` | `paper/make_numbers.py` |
| transition cost over fresh processes | `transition_sessions_3090/s{1..6}_*_first.json`, `host.txt`: six processes, odd ones measuring evenly spaced placement first, even ones nested first (`--nested-first`), transitions only (`--skip-latency`) | `experiments/placement/benchmark.py --max-k 14 --transition-reps 5 --skip-latency` | `experiments/placement/bench_analyze.py` |
| single-session transition cost and latency parity | `placement_bench_{3090,4090,5070ti}.json`* and the runs at `--max-k 14`. `_nestedfirst` and `_partA_swapped` measured nested placement first; `placement_bench_3090new_swapped.json` reversed the order of the latency part only, so its transitions were measured evenly spaced first. `placement_bench_4090.json` uses the paths `benchmark.py` builds at its default `--max-k 33` (single-level moves 48/8) and `placement_bench_3090.json` paths it does not build (56/8); both differ from the matched `--max-k 14` paths of the other runs (124/8), so their speedups are not comparable with the other runs | `experiments/placement/benchmark.py` | `experiments/placement/bench_analyze.py` |
| output equivalence across placements | `placement_correctness_3090.json`* | `experiments/placement/correctness.py` | `paper/make_numbers.py` |
| placement end to end | `adaptive_cost_{3090,4090}.json` | `experiments/placement/adaptive_cost.py` | values read directly |
| spread and latency | `spread_latency_4090.json` | `experiments/placement/spread_latency.py` | `paper/make_numbers.py` |
| pipeline rebuild cost | `bistability_3090.json`, `rebuild_only_3090.json`, `transition_frequency_3090.json`, `buffer_placement2_3090.json`, `iso_{events,stream}_3090.json`, `reuse_stream_3090.json`, `stream_identity_3090.json`, `stream_reuse_value_3090.json`, `rebuild_4090.json`, `clock_ramp_*_3090.json`, `churn_recovery_*.json`, `transition_residue_3090.json`, `pinning_scaling_3090.json` | `experiments/probes/`, `experiments/placement/` | `paper/make_numbers.py` for the numbers in the paper; the other values read directly |
| compute contention | `compute_interaction_3090.json`; also `compute_contention_3090.json`*, `compute_boundary_results_3090.json`* | `experiments/contention/interaction.py`; `run.py`, `boundary.py` | `paper/make_numbers.py`; `experiments/contention/analyze.py` for `compute_contention_3090.json`; `experiments/switching/analyze.py --input data/compute_boundary_results_3090.json` for the boundary run |
| two tenants on one GPU | `colocation_results_3090.json`* | `experiments/colocation/run.py` | values read directly |

\* no `meta` in the file; produced by the listed script, except the transition paths of `placement_bench_3090.json`.

Individual experiments can be run directly, for example:

```
VLA_RESULTS=results python experiments/characterize/calibrate.py     # latency per residency level
VLA_RESULTS=results python experiments/placement/eviction.py --demotion clean
VLA_RESULTS=results VLA_PROFILES=results/profiles.json python experiments/trace/run.py --reps 1 --phase-calls 2
```

Set `VLA_RESULTS=results` when running experiments directly, so their output stays out of the committed `data/`.

`nvidia/PhysicalAI-Autonomous-Vehicles`, the source of the driving clips, is gated: request access on its Hugging Face page (approval is automatic), then use any token with read access. A fine-grained token additionally needs the permission to read public gated repositories you can access. The model itself is not gated. Place the token where `huggingface_hub` stores tokens, or export `HF_TOKEN`. Setup and `reproduce.sh` honour `VENV` for a virtualenv to activate, and setup honours `WORKDIR` for where the upstream clones live and downloads the model into the default Hugging Face cache, where the experiments load it from. Experiments honour `ALPAMAYO_HOME` for a clone that is not a sibling of this repository and `VLA_RESULTS` for an output directory.

## Foundation

This project extends `aveeslab/oom-free-alpamayo` (commit `b724a08`), the open-source release accompanying S. Roh, H. Kim and J.-C. Kim, "OOM-Free Alpamayo via CPU-GPU Memory Swapping for Vision-Language-Action Models," IEEE RTCSA 2026, pp. 114-124, DOI 10.1109/RTCSA71153.2026.00023 (arXiv:2605.11678), which depends on NVIDIA's open Alpamayo model and inference source. The model is described in NVIDIA, Y. Wang, et al., "Alpamayo-R1: Bridging Reasoning and Action Prediction for Generalizable Autonomous Driving in the Long Tail," arXiv:2511.00088, 2025. Related work is surveyed in `literature-survey.md` and in the paper.
