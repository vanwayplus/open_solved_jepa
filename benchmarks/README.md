# `open_solved_jepa` Benchmark Suite & Leaderboard

Standalone, JSON-backed benchmark archive comparing the **Leaked Original Specs**, our **Zero-Template `V0` Reproduction (`src/`)**, and **Published Paper Baselines** across all **40 official `LIBERO` tasks**, **real 3D MuJoCo RGB bidirectional emergent antonym reversal (zero hand-written templates)**, and the **3-camera bimanual clutter stress test**.

Every JSON in this directory is directly reproducible by a script in [`src/`](../src/). Machine-readable summary: [`leaderboard.json`](leaderboard.json).

---

## 1. Spec-by-Spec Replication Table (`Leaked Original` vs. `Our V0 Reproduction`)

| Spec / Module | Leaked Original Reference *(unpublished)* | **Our `V0` Reproduction** (`src/`) |
| --- | --- | --- |
| **Parameters** | `~18M` | **`15.16M`** active training / **`10.16M`** inference (`16.22M` full class; [`src/bench_v0_latency.py`](../src/bench_v0_latency.py)) |
| **Closed-Loop Latency (H200)** | `~2 ms` (`~500 Hz`) | **`1.62 ms`** eager (`616 Hz`) / **`0.44 ms`** CUDA Graph *(isolated `act_direct`)* |
| **Visual Backbone** | Small pure-VA visual encoder | ImageNet-pretrained `ResNet-18 + SpatialSoftmax` *(no robot/VLA pretraining)* |
| **Language Alignment** | `siglip_cka_delta_hybrid` (`val_cos ≈ 0.73`) | **Zero-Template Centered `SigLIP` + Bilinear $\Delta z$** (`val_cos = 0.739`, `CKA = 0.742`, `Goal R@1 = 100%`) |
| **Action Head** | Single-pass zero-search deterministic MLP (`INTACT`) | **Official `INTACT` `IntentActionActor`** *(direct import from `zju3dv/SADL`, 4-slot MLP)* |

---

## 2. Benchmark Suites & Raw JSON Index

### Suite 01 — Official 40-Task `LIBERO` (`01_libero_40/`)
- [`published_baselines.json`](01_libero_40/published_baselines.json) — Published literature baselines (`OpenVLA-OFT`, `π0`, `OpenVLA`, `Octo`, `Diffusion Policy`)
- [`v0_20shot_closedloop.json`](01_libero_40/v0_20shot_closedloop.json) — Zero-template `V0` + `Visual-Goal INTACT` + `Static Frame Align` (20 demos/task, 360 live 3D rollouts)
- [`v0_latency_and_params.json`](01_libero_40/v0_latency_and_params.json) — Reproducible parameter breakdown & isolated single-GPU NVIDIA H200 Eager / CUDA Graph latency (`src/bench_v0_latency.py`)

| Model / Protocol | Train Demos/Task | Params | Latency | `Spatial` | `Object` | `Goal` | `LIBERO-10` | **40-Task Avg** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OpenVLA-OFT` *(paper ref)* | Full (50) | 7B | ~30 ms | 97.5% | 98.1% | 96.8% | 96.0% | **97.1%** |
| `π0 / π0.5` *(paper ref)* | Full (50) | ~3B | ~60 ms | ~96%+ | ~97%+ | ~95%+ | ~94%+ | **~95.5%+** |
| `OpenVLA-7B` *(paper ref)* | Full (50) | 7B | ~150 ms | 84.7% | 88.4% | 79.2% | 53.7% | **76.5%** |
| `Octo-93M` *(paper ref)* | Full (50) | 93M | ~20 ms | 78.9% | 85.7% | 84.6% | 51.1% | **75.1%** |
| `Diffusion Policy` *(paper ref)* | Full (50) | ~25M | ~50 ms | 78.2% | 85.6% | 74.0% | 48.5% | **71.6%** |
| **`V0` (`Centered Δz`, 20-shot)** | **20-shot** | `15.16M` | **`1.62 ms`** *(iso.)* | 30.0% | **66.7%** | **66.7%** | **23.3%** | **46.7%** |
| `Visual-Goal INTACT` *(25-step image oracle)* | 20-shot | `12.46M` | ~1.6 ms | **40.0%** | 40.0% | 56.7% | 16.7% | 38.3% |
| `Static Frame/Endpoint Align` *(ablation)* | 20-shot | `13.51M` | ~1.6 ms | 36.7% | 6.7% | 20.0% | 6.7% | 17.5% |

### Suite 02 — Unseen Language, Adverb Scaling & 3D Bidirectional Emergent Reversal (`02_unseen_language/`)
- [`v0_unseen_verb_adverb.json`](02_unseen_language/v0_unseen_verb_adverb.json) — LIBERO-40 held-out cross-modal alignment (`val_cos = 0.739`, `CKA = 0.742`), 10-way within-suite `R@1` (`88.1%` overall, `100%` on `LIBERO-Goal`), and 160-trial offline unseen-adverb scaling (`37.5%` accuracy, `1.201×` tangent norm ratio)
- [`v0_live_demos.json`](02_unseen_language/v0_live_demos.json) — Pixel-identical room 3-branching (`L1 = 0.000`; `put bowl on stove` @ 100 ticks, `turn on stove` @ 82 ticks) and live zero-template unseen-adverb drawer speed scaling (`2.07 → 5.75 → 9.30 cm/s`, **`4.49×`**; Fast succeeded @ 113 ticks)
- [`bidirectional_zero_wlex_3d.json`](02_unseen_language/bidirectional_zero_wlex_3d.json) — **Live 3D MuJoCo RGB Bidirectional Emergent Antonym Reversal Suite** (`src/bidirectional_emergent_reversal.py`, 800 live 3D closed-loop rollouts, **zero hand-written templates**):

| Model (All Sharing Identical Frozen Pure-VA 3D JEPA) | Open/Close White Box *(Unseen Comp.)* | Push/Pull Red Block *(Unseen Verb)* | Pick/Put Red Block *(Cross-Obj)* | Slide L/R Red Block *(Unseen Verb)* | **4-Pair Aligned Macro** | Raise/Lower *(Orth. Bound.)* |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Bidir Centered Bilinear Δz` (Repo Head)** | **100.0%** | **87.5%** *(100% rev)* | 50.0% *(100% rev)* | **62.5%** | **75.0%** | 50.0% |
| **`Bidir Centered Linear Δz`** | **100.0%** | **100.0%** | **68.8%** | 31.2% | **75.0%** | 0.0% |
| `Bidir Centered 2-Layer MLP Δz` | 0.0% *(overfits)* | 100.0% | 100.0% | 50.0% | 62.5% | 0.0% |
| `Bidir Static Frame Align` *(Control)* | 6.2% | 56.2% | 43.8% | 0.0% | **26.6%** | 0.0% |
| `One-Way Data Control` *(No Opposite Demos)* | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% |

> **Metric scope (`BOTH_RIGHT_3D`)**: this is an **end-effector displacement-direction diagnostic**, not a manipulation-success / outcome metric. It checks only that the two displacement cosines against the ground-truth motion axes exceed `0.35`; contact, grip, and object outcome do not enter the score (see `src/bidirectional_emergent_reversal.py`, `closed_loop_both_right_3d`). A zero-GPU, reproducible text-only open-loop control ([`scripts/check_direction_control.py`](../scripts/check_direction_control.py)) saturates all four aligned pairs at `64/64` even at `1%` action scale (mean net travel `1.317–1.700 mm`), while shuffled supervision drops to `0/64`. Report `closed_loop_rev_rate` (`dc < 0`) alongside `BOTH_RIGHT_3D` and interpret the 75.0% macro as directional alignment rather than task completion — see issue #6.

### Suite 03 — Bimanual Handoff & Clutter Stress Test (`03_bimanual_stress_test/`)
- [`bimanual_yank_clutter.json`](03_bimanual_stress_test/bimanual_yank_clutter.json) — 3-camera 14-DoF bimanual red-block handoff (`Clean 40%`, `Mid-Air Yank 30%`, `Duplicate Red Distractors 0.0%`, reproducible via `src/bimanual_handoff.py`)

---

## 3. Submitting Future Iterations

To benchmark a new architecture or improvement against `V0` and published `LIBERO` baselines, add your evaluation JSON under `01_libero_40/` and append an entry to [`leaderboard.json`](leaderboard.json) with:
1. Trainable & frozen parameter counts (`params_trainable_m`);
2. Isolated single-GPU closed-loop latency (`isolated_gpu_latency_eager_ms`);
3. Exact per-suite closed-loop success rates across all 4 official `LIBERO` suites plus reproducible training/eval commands.
