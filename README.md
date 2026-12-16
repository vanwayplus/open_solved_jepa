<div align="center">

# open_solved_jepa

**Unofficial Reproduction & Empirical Audit of *"I Have Solved JEPA / Platonic INTACT"* (`siglip_cka_delta_hybrid`)**

<p>
  <a href="https://vanwayplus.github.io/open_solved_jepa/"><img src="assets/badges/blog.svg" height="24" alt="Project Blog (GitHub Pages)"></a>
  <a href="https://x.com/Evanwwwwei"><img src="assets/badges/author_x.svg" height="24" alt="Repro Author X (@Evanwwwwei)"></a>
  <a href="https://x.com/DavidSunok47"><img src="assets/badges/orig_x.svg" height="24" alt="Original X Post (@DavidSunok47)"></a>
  <a href="https://x.com/HaoZhang623"><img src="assets/badges/thread_x.svg" height="24" alt="Follow-up X Thread (@HaoZhang623)"></a>
</p>
<p>
  <a href="docs/TECHNICAL_REPORT.md"><img src="assets/badges/report_en.svg" height="24" alt="English Technical Report"></a>
  <a href="docs/FAQ_CN.md"><img src="assets/badges/faq_cn.svg" height="24" alt="中文大白话解读 & FAQ"></a>
  <a href="benchmarks/"><img src="assets/badges/benchmarks.svg" height="24" alt="Benchmark Suite & Leaderboard JSONs"></a>
</p>

</div>

> [!IMPORTANT]
> **Unofficial Reproduction Disclaimer (非官方复现声明)**:
> - **EN**: This repository is **NOT the original author's official code release** and is unaffiliated with Junhan Sun ([@DavidSunok47 on X](https://x.com/DavidSunok47)). Following the viral Dec 13, 2026 X post (*"I have completely solved JEPA. A new era—the multimodal era—is coming. I will open-source it."* — see [@DavidSunok47](https://x.com/DavidSunok47) and quote thread [@HaoZhang623](https://x.com/HaoZhang623)), for which official code/paper have not yet been published, **this repository is strictly an independent community reproduction and stress-test version** reconstructed from leaked plots and the author's prior open-source [SADL](https://github.com/zju3dv/SADL) / [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) primitives.
> - **中文**：本仓库**不是原作者官方开源版本**，仅为**第三方独立复现与压力测试版本**。针对 X 热帖（[@DavidSunok47](https://x.com/DavidSunok47) 与转述帖 [@HaoZhang623](https://x.com/HaoZhang623)），因官方尚未发布论文与代码，本项目仅基于流传实验截图与作者过往开源的 `SADL` / `INTACT-JEPA` 组件进行机制重建与实测验证。

## What this repo does

This is an unofficial reconstruction of a proposed JEPA-style visuomotor policy. The main model takes two camera images, proprioception, an instruction, and the previous action chunk. A dual-view ResNet-18 encoder produces a latent state. A frozen SigLIP text embedding, split into a learned polarity and tempo subspace plus a residual, produces a predicted latent displacement. The imported SADL `IntentActionActor` maps the state and displacement to a 5 by 7 action chunk in one pass. A second script trains a separate bimanual red-block policy.

> [!WARNING]
> **Audited snapshot, 2026-12-15.** The findings below come from the files at `fe5a803`. They replace unsupported claims that appeared in the earlier version of this README.
>
> - The core pipeline is implemented, but the clone contains no LIBERO data, no checkpoints, no run logs, no SADL checkout, and no tests or CI. The JSON files are archived aggregates, not independently reproduced runs.
> - The saved closed-loop scores recompute from the per-task records: `platonic_intact` records 51.7% at 20 demos per task and 57.5% at 10, against 17.5% for `frame_align`. Those are two different training recipes, not a one-factor ablation. The claimed BatchNorm cause and the proposed LayerNorm or EMA fix are not established by the summary JSON.
> - The stored mean planner time is about 34.4 ms for the 20-shot Platonic run and 3.9 ms for its 10-shot run. No shipped code produces the 1.83 ms or 0.48 ms figures, and there is no CUDA graph path.
> - The systematic held-out adverb check reports 16.25% scaling accuracy and a 0.997 fast/slow motor ratio. A three-prompt demo reports 4.39x, but slow and steady both fail. The 66.7% reversal result mixes validation and training candidates, fits its lexical axes from labeled opposite-verb templates, and measures offline action direction, not task success.
> - The bimanual JSON holds three rates with no per-seed rows. Its perturbation is a scripted pose constraint, and the success check does not verify a handoff or release.
>
> Read [What this repo does, and what its evidence supports](docs/WHAT_THIS_REPO_DOES.md) for the full explanation. Run `python scripts/verify_claims.py` to recompute the archived aggregates and check local links without a GPU. The [technical report](docs/TECHNICAL_REPORT.md), [Chinese FAQ](docs/FAQ_CN.md), and [project blog](index.html) are the original author narrative. Their banners point to the corrections here.

---

## Contents / 目录

1. [Spec-by-Spec Replication Table (`Leaked Original` vs. `Our V0 Reproduction`)](#1-spec-by-spec-replication-table-leaked-original-vs-our-v0-reproduction)
2. [Standalone Benchmark Suite (`benchmarks/`): Official 40-Task `LIBERO` vs. Published Baselines](#2-standalone-benchmark-suite-benchmarks-official-40-task-libero-vs-published-baselines)
3. [Core Mechanism & Alignment Architecture (De-Hyped)](#3-core-mechanism--alignment-architecture-de-hyped)
4. [Live 3D MuJoCo Demonstrations](#4-live-3d-mujoco-demonstrations)
5. [Internal Ablations & Three Hard Structural Limitations](#5-internal-ablations--three-hard-structural-limitations)
6. [Repository Structure & Quick Start](#6-repository-structure--quick-start)
7. [Citation & License](#7-citation--license)

---

## 1. Spec-by-Spec Replication Table (`Leaked Original` vs. `Our V0 Reproduction`)

| Spec / Module | Leaked Original *(unpublished ref)* | **Our `V0` Reproduction** (`src/`) |
| --- | --- | --- |
| **Parameters** | `~18M` | `15.29M` gradient-receiving / `10.28M` inference-executed in `platonic_intact` *(static audit; no tracked counter)* |
| **Planner latency** | `~2 ms` (`~500 Hz`) *(unpublished reference)* | **33.6–35.2 ms** mean `act_direct` plus CUDA sync in the saved 20-shot Platonic JSON; **3.9 ms** in the stored 10-shot run |
| **Visual Backbone** | Small pure-VA visual encoder | `ResNet-18 + SpatialSoftmax` (dual-cam + proprio) |
| **Language Alignment** | `siglip_cka_delta_hybrid` (`val_cos ≈ 0.73`) | Archived: `val_cos = 0.738`, `Linear CKA = 0.723`, 10-way `R@1 = 91.9%` (`100%` Goal) |
| **Action Head** | Single-pass zero-search deterministic MLP (`INTACT`) | **Official `INTACT` `IntentActionActor`** *(direct import from `zju3dv/SADL`, 4-slot MLP)* |
| **Offline diagnostics** | Conversational speed and antonym flip | Reversal **66.7%** motor / **83.3%** latent (`0%` Open/Close); held-out adverb scaling **16.25%**, motor ratio **0.997** |

---

## 2. Archived Benchmark Suite (`benchmarks/`): 40-Task `LIBERO` and Uncited Reference Values

The archived benchmark JSONs and the machine-readable leaderboard live in **[`benchmarks/`](benchmarks/)** ([README](benchmarks/README.md) · [leaderboard](benchmarks/leaderboard.json)). The four files in [`results/`](results/) are byte-identical mirrors. These files are aggregate summaries. Data, checkpoints, and raw run logs are absent, and several summary files have no generator in this repository. Run `python scripts/verify_claims.py` to check their arithmetic and local links.

| Model / Protocol | Train Demos/Task | `LIBERO-Spatial` | `LIBERO-Object` | `LIBERO-Goal` | `LIBERO-10` (Long) | **40-Task Macro Avg** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OpenVLA-OFT`** *(uncited reference)* | Full (50) | 97.5% | 98.1% | 96.8% | 96.0% | **97.1%** |
| **`π0 / π0.5`** *(uncited reference)* | Full (50) | 96.0% | 97.0% | 95.0% | 94.0% | **95.5%** |
| **`OpenVLA`** *(uncited reference)* | Full (50) | 84.7% | 88.4% | 79.2% | 53.7% | **76.5%** |
| **`Octo`** *(uncited reference)* | Full (50) | 78.9% | 85.7% | 84.6% | 51.1% | **75.1%** |
| **`Diffusion Policy`** *(uncited reference)* | Full (50) | 78.2% | 85.6% | 74.0% | 48.5% | **71.6%** |
| **`V0`: `Platonic INTACT` (20-shot)** (`src/`) | **20-shot** | **63.3%** | **73.3%** | 53.3% | **16.7%** | **51.7%** |
| **`V0`: `Platonic INTACT` (10-shot)** (`src/`) | **10-shot** *(few-shot)* | **70.0%** | **73.3%** | **66.7%** | **20.0%** | **57.5%** |
| `Visual-Goal INTACT` *(25-step image oracle)* | 20-shot | 40.0% | 40.0% | 56.7% | 16.7% | 38.3% |
| `Static Frame/Endpoint Align` *(different training recipe)* | 20-shot | 36.7% | 6.7% | 20.0% | 6.7% | 17.5% |

> **What the archive supports**: The saved scores are 51.7% at 20-shot and 57.5% at 10-shot for `platonic_intact`, against 17.5% for `frame_align`. The 2.95x ratio is arithmetic from those two archived recipes. The recipes differ in regularizer and loss weights, so the table does not isolate tangent alignment as the cause. The baseline rows are uncited reference values with a different demonstrated-data budget and no shared protocol metadata. They do not support a protocol-matched ranking. The 16.7% to 20.0% LIBERO-10 scores do show weak long-horizon success, but no intervention establishes memory as the cause.
>
> **Why did the 10-shot score exceed the 20-shot score?** The archive has 69 successes out of 120 for 10-shot and 62 for 20-shot. The 10-shot run wins 10 tasks, the 20-shot run wins 11, and 19 tie. The [forensic JSON](benchmarks/01_libero_40/shot_ablation_bn_forensics.json) stores one summary per run. It has no per-channel history, intervention, seed repeats, or checkpoints. Its BatchNorm running-variance explanation and proposed LayerNorm or EMA fix remain untested hypotheses.

---

## 3. Core Mechanism & Alignment Architecture (De-Hyped)

<p align="center">
  <img src="assets/00_architecture_alignment.png" width="100%" alt="Architecture & Tangent-Space Alignment Pipeline">
</p>

The project's premise is that antonym commands (`"open the drawer"` vs. `"close the drawer"`) have close `SigLIP` embeddings because static nouns dominate their energy. No shipped probe or saved output computes the quoted `+0.953` cosine or the `95%` noun-energy share. The project's reconstruction maps language to predicted latent displacement instead of pulling static states toward sentence vectors.

Instead, `platonic_intact` is designed to keep the visual-motor latent manifold $`\mathcal{M}_z`$ separate from text (`SADL + SIGReg` + `ARPredictor` + `IntentActionActor`, with stop-gradient $`\mathrm{sg}(z_t)`$) and to align language to the **latent state displacement** $`\Delta z_t = z_{t+\tau} - z_t`$ :

1. **Orthogonal SigLIP Decomposition**: split frozen `SigLIP` $`e(u)`$ into a **761-D object/spatial locus** $`e_{\mathrm{locus}}(u) = (I - \Pi_{\mathcal{A}})e(u)`$ and a **bias-free odd-symmetric polarity & tempo fiber** $`v_{\mathrm{dir}}(u)`$.
2. **Fiber-Linear Tangent-Bundle Morphism**:

```math
\hat{m}_t(z_t, u) = \gamma_{\mathrm{tempo}}(u)\cdot J_\psi\big(\mathrm{sg}(z_t),\, e_{\mathrm{locus}}(u)\big)\,v_{\mathrm{dir}}(u)
```

3. **Zero-search action head**: feed $`\hat{m}_t`$ directly into the 4-slot `IntentActionActor` $`G([z_t, \hat{m}_t, z_t \odot \hat{m}_t, A(a_{t-1})])`$. The tangent loss mixes cosine, SmoothL1 on vectors and norms, linear CKA, a text-fiber CKA term, and an adjacent-row cosine term. This is an unofficial reconstruction. No official implementation is shipped to compare it against.

`W_lex` is fitted by ridge regression from synthetic opposite-verb templates that cover the tested pairs. The polarity map is odd in its coordinates, but the residual locus, nonlinear Jacobian, and tempo gain also change between prompts. The code does not guarantee that opposite sentences produce inverted displacements.

---

## 4. Recorded 3D MuJoCo demonstrations

These GIFs are qualitative media shipped with the repository. They are not independent reruns and do not establish the claims in their old captions. The linked JSON files are the only shipped evidence for these demos.

### 1. Same-room branching (two of three archived runs succeed)
<p align="center">
  <img src="assets/03_demo1_same_room_3_fates.gif" width="96%" alt="Same Room 3 Fates">
</p>

The three branches share frame 0 and receive different prompts. The stored results record successes for `"put the bowl on the stove"` and `"put the bowl on the plate"`. `"turn on the stove"` fails after 220 ticks. See [`v0_live_demos.json`](benchmarks/02_unseen_language/v0_live_demos.json).

### 2. Single-task adverb demo (only the fastest run succeeds)
<p align="center">
  <img src="assets/04_demo2_voice_speed_control.gif" width="96%" alt="Unseen Adverb Speed Control">
</p>

The saved mean speeds are 2.04, 3.57, and 8.95 cm/s for three prompts on one task. The 2.04 and 3.57 cm/s runs both hit the 340-tick limit and fail. The 8.95 cm/s run succeeds at 122 ticks. The 4.39x ratio is an exploratory comparison across unequal horizons and outcomes, not evidence of general speed control.

### 3. Prompt-switch reversal illustration (no post-switch success check)
<p align="center">
  <img src="assets/05_demo3_counterfactual_reversal.gif" width="52%" alt="Prompt-Switch Reversal Illustration">
</p>

The script switches the prompt when the task reports success or at tick 105. It records no post-switch task success. The stored forward and reversal displacements have dot product -0.00962, almost orthogonal.

### 4. Bimanual handoff (three aggregate rates only)
<p align="center">
  <img src="assets/06_demo4_bimanual_handoff_and_limit.gif" width="96%" alt="Bimanual Handoff and Clutter Limit">
</p>

The script averages ten runs for each of clean, perturbed, and cluttered conditions. The JSON stores only three rates: 0.4, 0.3, and 0.0. It contains no per-seed rows or logs. The perturbation is a scripted pose displacement and hold, not a measured physical yank. The success check does not verify a handoff or pad contact. See [`bimanual_yank_clutter.json`](benchmarks/03_bimanual_stress_test/bimanual_yank_clutter.json).

---

## 5. Claimed limitations and what is actually tested

<p align="center">
  <img src="assets/01_cover_same_style_card.png" width="100%" alt="1:1 Scorecard Reproduction">
</p>

<p align="center">
  <img src="assets/02_three_panel_benchmark.png" width="100%" alt="3-Panel Quantitative Benchmark">
</p>

The archived scores show weak LIBERO-10 success and complete failure on the Open/Close reversal category. The explanations below are hypotheses from the original narrative. No shipped experiment isolates their causes.

1. **Limited task memory.** The deployed policy uses the current frame and previous action chunk. It cannot carry task-progress state by construction. No intervention adds memory or shows that missing memory causes the 16.7% LIBERO-10 score.
2. **Weak lexical axes.** `W_lex` is a fitted linear structure, not a learned language encoder. The saved Open/Close result is 0 of 30 for both motor and latent reversal. The quoted `"lexical axis drift"` mechanism was not measured.
3. **A narrow bimanual setup.** The separate red-block policy records 0.4 clean, 0.3 under the scripted perturbation, and 0.0 with duplicate blocks. Only the three rates are published. The experiment does not measure feature averaging or show that missing VLM grounding causes the failures.

The figures also contain hardcoded labels. The cover card hardcodes its speed bars and "success" ticks, so screen 2 shows success even though `demos_metrics.json` records failure. `assets/08_training_convergence.png` labels a final `val_cos` of 0.783, while the archived evaluation records 0.738. The repository does not contain the training history needed to regenerate that plot.

---

## 6. Repository structure, verification, and reproduction status

```text
open_solved_jepa/
├── benchmarks/                     # Archived benchmark JSONs and machine-readable leaderboard
│   ├── README.md                   # Protocol caveats and archived score tables
│   ├── leaderboard.json            # Summary across suites; some fields are not generated by src
│   ├── 01_libero_40/               # Reference values + 20-shot/10-shot results + forensic summary
│   ├── 02_unseen_language/         # Offline alignment, reversal, adverb, and demo aggregates
│   └── 03_bimanual_stress_test/    # Three bimanual success rates
├── assets/                         # Diagrams, plots, storyboards, and GIFs; some labels are hardcoded
├── docs/
│   ├── WHAT_THIS_REPO_DOES.md      # Plain-language audit, evidence table, and reproduction gaps
│   ├── TECHNICAL_REPORT.md         # Original author narrative, superseded by the audit banner
│   └── FAQ_CN.md                   # Original Chinese narrative, superseded by the audit banner
├── results/                        # Aggregate evaluation JSONs, byte-identical to benchmark copies
├── scripts/
│   └── verify_claims.py            # Recompute archived arithmetic and check local links
├── src/
│   ├── cka_losses.py               # Linear CKA, tangent hybrid loss, and SADL + SIGReg wrapper
│   ├── models.py                   # Encoder, tangent head, predictor, and SADL action head
│   ├── dataset.py                  # LIBERO loader, action windows, and lexical basis builder
│   ├── train.py                    # Trainer for visual_intact, frame_align, and platonic_intact
│   ├── eval_offline.py             # Alignment, within-suite R@1, reversal, and adverb checks
│   ├── eval_mujoco.py              # Closed-loop evaluation and GIF recorder
│   ├── bimanual_handoff.py         # Separate 3-camera red-block handoff experiment
│   ├── plot_results.py             # Benchmark and convergence plots
│   ├── render_architecture_diagram.py
│   └── render_same_style_card.py
├── index.html                      # Bilingual project page, superseded by its audit banner
└── requirements.txt
```

### Verify the archive without a GPU

```bash
python scripts/verify_claims.py
```

The script uses only the Python standard library. It checks the mirrored files, recomputes the LIBERO and offline totals, counts the stored outcomes, and checks local Markdown links. It cannot verify that the runs happened or that the causal explanations are true.

### What a full reproduction requires

The clone does not contain the external inputs. A run needs:

- the LIBERO package and assets, which are not listed in `requirements.txt`, and the 40 HDF5 task files under `./data/libero/<suite>/` or another path accepted by the loader;
- a pinned checkout of `zju3dv/SADL` at `third_party/SADL`;
- a CUDA-enabled PyTorch installation plus the requirements in `requirements.txt`, including `timm`, `robosuite`, `mujoco`, and `h5py`;
- cached or downloadable pretrained ResNet-18 and `google/siglip-base-patch16-224` weights; and
- checkpoints under `./runs/{visual_intact,frame_align,platonic_intact}.pt` from your own training run, or the corresponding 10-shot output directory.

The original quick-start commands are kept below for reference. They were not run during the audit and assume that the missing setup above is already complete. Use only checkpoints you trust because the evaluation scripts load them with `torch.load(..., weights_only=False)`.

```bash
pip install -r requirements.txt
git clone https://github.com/zju3dv/SADL.git third_party/SADL

python src/train.py --modes visual_intact,frame_align,platonic_intact --train-demos 20 --steps 2200 --batch-size 128
python src/train.py --modes platonic_intact --train-demos 10 --steps 2200 --batch-size 128 --out-dir ./runs_10shot

python src/eval_offline.py
MUJOCO_GL=egl python src/eval_mujoco.py --episodes-per-task 3
MUJOCO_GL=egl python src/bimanual_handoff.py
```

---

## 7. Citation & License

If you find this open reproduction, benchmark suite, or empirical audit helpful, please cite this repository alongside the foundational open-source `INTACT` and `SADL` works that our implementation builds upon:

```bibtex
@misc{opensolvedjepa2026,
  title        = {{open\_solved\_jepa}: An Unofficial 40-Task Reproduction and Empirical Audit of Tangent-Bundle Language Grounding for JEPA Action World Models},
  author       = {{open\_solved\_jepa Contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/vanwayplus/open_solved_jepa}}
}

@misc{sun2026intact,
  title         = {{INTACT}: Isomorphic Intent-to-Action Learning for Search-Free World Models},
  author        = {Sun, Junhan and Zhao, Hao and Zhang, Guofeng},
  year          = {2026},
  eprint        = {2607.26056},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2607.26056}
}

@article{sun2026sadl,
  title   = {{SADL}: On the Demand-Supply Geometry of Representation Collapse},
  author  = {Sun, Junhan and Feng, Yigui and Liu, Mingzhe and Xu, Haoyan and
             Ye, Lei and Han, Ziqi and Bai, Hanru and Zhang, Yanzhao and
             Zhao, Hao and Zhang, Guofeng},
  journal = {arXiv preprint arXiv:2611.21596},
  year    = {2026}
}
```

**License**: MIT License. Built on top of MIT-licensed [zju3dv/SADL](https://github.com/zju3dv/SADL), [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
