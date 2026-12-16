# `open_solved_jepa` Benchmark Suite & Leaderboard

JSON-backed archive of the reconstructed `V0` (`src/`), uncited literature reference values, and reported results for 40 LIBERO tasks, offline language checks, and a bimanual clutter test.

These files are aggregate summaries, not raw run logs. No data, checkpoints, or training histories are shipped, and not every JSON has a generator in `src/`. Four [`results/`](../results/) files are byte-identical mirrors. Run `python scripts/verify_claims.py` from the repository root to recompute the archived arithmetic and local links. See [What this repo does](../docs/WHAT_THIS_REPO_DOES.md) for the evidence limits. Machine-readable summary: [`leaderboard.json`](leaderboard.json).

---

## 1. Reported spec comparison

| Spec / Module | Leaked Original Reference *(unpublished)* | **Our `V0` Reproduction** (`src/`) |
| --- | --- | --- |
| **Parameters** | `~18M` | Static audit agrees with about `15.29M` gradient-receiving and `10.28M` inference-executed in `platonic_intact`; no tracked counter produces these values |
| **Planner latency** | `~2 ms` (`~500 Hz`) | Saved 20-shot planner means are `32.7–35.5 ms`; the stored 10-shot Platonic run is `3.7–4.1 ms`. The earlier `1.83 ms` and `0.48 ms` values have no generator, and no CUDA Graph path exists in `src/` |
| **Visual Backbone** | Small pure-VA visual encoder | `ResNet-18 + SpatialSoftmax` (dual-cam + proprio) |
| **Language Alignment** | `siglip_cka_delta_hybrid` (`val_cos ≈ 0.73`) | Archived: `val_cos = 0.738`, `Linear CKA = 0.723`, 10-way within-suite `R@1 = 91.9%` (`100%` Goal) |
| **Action Head** | Single-pass zero-search deterministic MLP (`INTACT`) | **Official `INTACT` `IntentActionActor`** *(direct import from `zju3dv/SADL`, 4-slot MLP)* |

---

## 2. Benchmark suites and archived JSON index

### Suite 01 — Official 40-Task `LIBERO` (`01_libero_40/`)
- [`published_baselines.json`](01_libero_40/published_baselines.json) — Uncited reference values (`OpenVLA-OFT`, `π0`, `OpenVLA`, `Octo`, `Diffusion Policy`)
- [`v0_20shot_closedloop.json`](01_libero_40/v0_20shot_closedloop.json) — `V0` + `Visual-Goal INTACT` + `Static Frame Align` (20 demos/task, 360 rollouts)
- [`v0_10shot_closedloop.json`](01_libero_40/v0_10shot_closedloop.json) — **`10-Shot` Few-Shot `V0`** (ONLY 10 demos/task, 120 rollouts, same 2,200 steps)
- [`shot_ablation_bn_forensics.json`](01_libero_40/shot_ablation_bn_forensics.json) — Summary-level hypothesis for the one-run score gap between 10-shot (`57.5%`) and 20-shot (`51.7%`)

| Model / Protocol | Train Demos/Task | `Spatial` | `Object` | `Goal` | `LIBERO-10` | **40-Task Avg** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OpenVLA-OFT` *(uncited reference)* | Full (50) | 97.5% | 98.1% | 96.8% | 96.0% | **97.1%** |
| `π0 / π0.5` *(uncited reference)* | Full (50) | 96.0% | 97.0% | 95.0% | 94.0% | **95.5%** |
| `OpenVLA-7B` *(uncited reference)* | Full (50) | 84.7% | 88.4% | 79.2% | 53.7% | **76.5%** |
| `Octo-93M` *(uncited reference)* | Full (50) | 78.9% | 85.7% | 84.6% | 51.1% | **75.1%** |
| `Diffusion Policy` *(uncited reference)* | Full (50) | 78.2% | 85.6% | 74.0% | 48.5% | **71.6%** |
| **`V0` (`Platonic INTACT`, 20-shot)** | **20-shot** | **63.3%** | **73.3%** | 53.3% | **16.7%** | **51.7%** |
| **`V0` (`Platonic INTACT`, 10-shot)** | **10-shot** *(few-shot)* | **70.0%** | **73.3%** | **66.7%** | **20.0%** | **57.5%** |
| `Visual-Goal INTACT` *(25-step image oracle)* | 20-shot | 40.0% | 40.0% | 56.7% | 16.7% | 38.3% |
| `Static Frame/Endpoint Align` *(ablation)* | 20-shot | 36.7% | 6.7% | 20.0% | 6.7% | 17.5% |

The `V0` rows recompute from the archived task records: 30 episodes per suite, 120 per model, 360 across the three 20-shot modes. The reference rows have no citations, run metadata, seeds, or shared protocol in this repository. The models also differ in training budgets and architecture, so the table does not support a protocol-matched ranking. The `frame_align` recipe uses different regularizer and loss weights from `platonic_intact`, so the `2.95x` ratio is not a one-factor ablation.

#### Why did the 10-shot score exceed the 20-shot score?

The archived runs contain 69 successes out of 120 for 10-shot and 62 for 20-shot. The 10-shot run wins 10 tasks, the 20-shot run wins 11, and 19 tie. [`shot_ablation_bn_forensics.json`](01_libero_40/shot_ablation_bn_forensics.json) stores one summary per budget and attributes the gap to a BatchNorm running-variance spike. It contains no per-channel history, seed repeats, intervention, logs, or checkpoints. The cause and the proposed LayerNorm or EMA fix remain untested hypotheses.

### Suite 02 — Offline language checks and recorded demos (`02_unseen_language/`)
- [`v0_unseen_verb_adverb.json`](02_unseen_language/v0_unseen_verb_adverb.json) — Archived tangent cosine `0.738`, linear CKA `0.723`, 10-way within-suite R@1 `91.9%` (`100%` Goal), and 120 of 180 motor-reversal probes. The reversal candidate pool includes training episodes and its lexical axes are fitted from labeled opposite-verb templates; the metric is offline action direction, not closed-loop success. Open/Close is 0 of 30.
- [`v0_live_demos.json`](02_unseen_language/v0_live_demos.json) — Two of three same-room branches succeed. A separate three-prompt demo records `2.04`, `3.57`, and `8.95 cm/s`; only the fastest run succeeds, so `4.39x` is exploratory. The systematic adverb check is 26 of 160 trials (16.25%) with a mean fast/slow motor ratio of 0.997.

### Suite 03 — Bimanual Handoff & Clutter Stress Test (`03_bimanual_stress_test/`)
- [`bimanual_yank_clutter.json`](03_bimanual_stress_test/bimanual_yank_clutter.json) — Three aggregate rates for a 3-camera red-block handoff: clean `0.4`, scripted perturbation `0.3`, and duplicate blocks `0.0`. The script averages ten runs per condition but this file has no per-seed rows, logs, or checkpoints. The perturbation is a pose constraint, and the success check does not verify a handoff or release.

---

## 3. Submitting Future Iterations

To benchmark a new architecture or improvement against `V0` and published `LIBERO` baselines, add your evaluation JSON under `01_libero_40/` and append an entry to [`leaderboard.json`](leaderboard.json) with:
1. Parameter counts and the command that produces them;
2. A timing protocol with hardware, what the timer includes, and variance;
3. Exact per-suite success rates, seeds, per-episode rows, checkpoints, and reproducible training and evaluation commands.
