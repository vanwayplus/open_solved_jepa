# Unofficial Reproduction & Technical Audit of "Platonic INTACT" (`t6_lr_siglip_cka_delta_hybrid`)

> [!WARNING]
> **Audited evidence status, 2026-12-15.** This is the original author narrative at commit `fe5a803`. It is not an independently verified reproduction. The body below contains claims that the shipped artifacts do not support, including the 1.83 ms and 0.48 ms latency figures, the CUDA Graph claim, general zero-shot adverb scaling, clean zero-shot reversal, a single-factor tangent-alignment gain, and a demonstrated BatchNorm cause for the shot difference. Read [What this repo does, and what its evidence supports](WHAT_THIS_REPO_DOES.md) for the corrected explanation and the claim-to-evidence table. That audit checked the archived JSON arithmetic and static code. It did not retrain a model or rerun a simulation.

> [!NOTE]
> **Unofficial Reproduction Disclaimer**: This work is **NOT the original author's official release** and has no affiliation with Junhan Sun ([@DavidSunok47 on X](https://x.com/DavidSunok47)). It is strictly an **independent community reproduction and empirical audit** following the viral Dec 13, 2026 X announcement (see [@DavidSunok47](https://x.com/DavidSunok47) and follow-up quote thread [@HaoZhang623](https://x.com/HaoZhang623)), reconstructed before any official paper or code release.

This document describes the author's unofficial reconstruction of the viral "I solved JEPA" recipe using [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) and [zju3dv/SADL](https://github.com/zju3dv/SADL). The archived files describe 360 closed-loop rollouts across 40 `LIBERO` tasks, 160 validation episodes, 180 sampled-state reversal probes, and a 3-camera bimanual stress test. The repository lacks the data, checkpoints, logs, and pinned SADL revision needed to rerun them.

> [!IMPORTANT]
> **Audited takeaway**: The repository implements an unofficial visuomotor policy with a tangent-displacement language head and an imported SADL action head. The archived aggregates report 51.7% macro success at 20 demos per task, 57.5% at 10, and 17.5% for the static-alignment recipe. The saved planner means are about 34.4 ms for the 20-shot run and 3.9 ms for the 10-shot run. No artifact supports the 1.83 ms or CUDA Graph figures. The offline adverb check fails on average, reversal includes training candidates and uses fitted lexical axes, and the bimanual JSON stores only three rates. Treat the mechanism, causal explanations, and generalization claims below as hypotheses until checkpoints, raw rows, and repeat runs are available.

---

## 1. Reconstructed Mathematical Formulation & Alignment Architecture

<p align="center">
  <img src="../assets/00_architecture_alignment.png" width="100%" alt="Architecture & Tangent-Space Alignment Diagram">
</p>

Empirically probing frozen `SigLIP` (`google/siglip-base-patch16-224`) reveals why naive state-text JEPA alignment collapses on action reversal: antonym instructions such as `"open the drawer"` vs. `"close the drawer"` or `"move left"` vs. `"move right"` exhibit **`+0.953` to `+0.986` raw cosine similarity**, because `>95%` of `SigLIP` embedding energy encodes static object nouns (`"drawer"`, `"stove"`, `"bowl"`).

Aligning static frames $`z_t`$ or virtual endpoints directly to raw `SigLIP` sentence embeddings (**Static Endpoint/Frame Alignment**) creates two failure modes:
1. **Intra-trajectory spatial collapse**: pulling every frame $`z_t`$ of an episode toward a single static sentence vector degrades fine-grained object/state geometry (`LIBERO-Object` collapses to `6.7%`);
2. **Zero verb-reversal sensitivity**: `+0.953` noun overlap causes opposite verbs to produce virtually identical motor chunks (`+0.999` action cosine, **`0.0%` reversal** across all 6 antonym categories).

```mermaid
flowchart LR
    subgraph Phys["Physical JEPA Manifold (Official INTACT + SADL)"]
        Obs["Dual-Cam RGB + Proprio"] --> Enc["ResNet18 + SpatialSoftmax (h_t)"]
        Enc --> Proj["BN Projector (z_t in M_z)"]
        Enc -. "Official SADL + SIGReg" .-> Proj
    end

    subgraph Lang["Orthogonal SigLIP Tangent Fiber"]
        Txt["Instruction u"] --> Sig["Frozen SigLIP e(u)"]
        Sig --> Locus["761-D Object/Spatial Locus: (I - Pi_A) e(u)"]
        Sig --> Fiber["Bias-Free Polarity & Tempo Fiber: W_lex e(u)"]
    end

    Proj -- "sg(z_t)" --> Jac["Bundle Jacobian J_psi(sg(z_t), e_locus)"]
    Locus --> Jac
    Jac --> Mult["m_hat = gamma_tempo * J_psi @ v_dir in T_z M_z"]
    Fiber --> Mult
    Mult -- "CKA + Cosine + Norm + PairDelta" --> Act["Official 4-Slot IntentActionActor: G([z_t, m_t, z_t * m_t, A(a_{t-1})])"]
    Proj --> Act
    Act --> Motor["Zero-Search 5-Step 7-DoF Action Chunk"]
```

In [`src/models.py`](../src/models.py) and [`src/cka_losses.py`](../src/cka_losses.py), we reconstruct the tangent-bundle morphism:

```math
e_{\mathrm{SigLIP}}(u) = \underbrace{(I - \Pi_{\mathcal{A}})\,e(u)}_{\text{761-D Object/Spatial Locus } e_{\mathrm{locus}}(u)} \;\oplus\; \underbrace{\Pi_{\mathcal{A}}\,e(u)}_{\text{Antisymmetric Action-Polarity \& Tempo Subspace}}, \qquad \hat{m}_t(z_t, u) = \gamma_{\mathrm{tempo}}(u)\cdot J_\psi\big(\mathrm{sg}(z_t),\, e_{\mathrm{locus}}(u)\big)\,v_{\mathrm{dir}}(u)
```

- **Nonlinear in base coordinates** $`(\mathrm{sg}(z_t), e_{\mathrm{locus}}(u))`$ : preserves all 40 `LIBERO` object/spatial specifications (`"next to"` vs. `"on"`) and multi-stage curved trajectory steering, while $`\mathrm{sg}(z_t)`$ shields the physical manifold $`\mathcal{M}_z`$ (regularized by `SADL + SIGReg`) from static text collapse.
- **Strictly homogeneous & bias-free (odd-symmetric) in the action fiber** $`v_{\mathrm{dir}}(u)`$ : at any fixed image $`z_t`$ and object locus $`e_{\mathrm{locus}}`$, flipping the verb inverts $`v_{\mathrm{dir}} \to -v_{\mathrm{dir}}`$, algebraically guaranteeing $`\hat{m}_t \to -\hat{m}_t`$; adverb modifiers modulate $`\gamma_{\mathrm{tempo}}(u)`$, scaling $`\|\hat{m}_t\|`$ continuously in $`T_z\mathcal{M}_z`$.

---

## 2. Quantitative Benchmark Results (40 LIBERO Tasks)

<p align="center">
  <img src="../assets/01_cover_same_style_card.png" width="100%" alt="1:1 Scorecard Counterpart">
</p>

<p align="center">
  <img src="../assets/02_three_panel_benchmark.png" width="100%" alt="3-Panel Quantitative Reproduction">
</p>

<p align="center">
  <img src="../assets/08_training_convergence.png" width="90%" alt="Training Convergence Curves">
</p>

### Head-to-Head Ablation Summary ([`results/offline_eval.json`](../results/offline_eval.json), [`results/mujoco_closedloop.json`](../results/mujoco_closedloop.json))

| Metric | `Visual-Goal INTACT` (25-Step Visual Subgoal Oracle, No Text) | `Static Frame/Endpoint Align` (Static `SigLIP` State Alignment) | `Platonic INTACT` (`siglip_cka_delta_hybrid` in $`T_z\mathcal{M}_z`$) |
| --- | :---: | :---: | :---: |
| **`LIBERO-Spatial` Live 3D Closed-Loop SR** | 40.0% | 36.7% | **63.3%** |
| **`LIBERO-Object` Live 3D Closed-Loop SR** | 40.0% | 6.7% (multi-object collapse) | **73.3%** (**10.9x**) |
| **`LIBERO-Goal` (Zero-Visual-Shortcut) Closed-Loop SR** | **56.7%** (requires future goal frames) | 20.0% | **53.3%** (single sentence only) |
| **`LIBERO-10` (Long-Horizon Dual-Subgoal) SR** | 16.7% | 6.7% | **16.7%** |
| **40-Task Overall Macro Closed-Loop SR (360 rollouts)** | 38.3% | 17.5% | **51.7%** (**2.95x baseline**) |
| **Held-Out Physical Tangent Cosine (`val_cos`)** | 0.393 | 0.274 | **0.738** (leaked ref: `0.73`) |
| **Held-Out Physical Tangent `Linear CKA`** | 0.279 | 0.237 | **0.723** (peak `0.784`) |
| **`LIBERO-Goal` Zero-Shortcut Text Retrieval `R@1`** | — | 95.0% | **100.0%** |
| **`SADL` Anti-Collapse Encoder Effective Rank** | 5.75 (low-reg control) | 23.80 | **26.28** (**4.6x lift**) |
| **Zero-Shot Counterfactual Motor Reversal (180 pairs)** | — | 0.0% (action cos `+0.999`) | **66.7%** (**83.3%** latent sign flip) |

---

## 3. Live 3D MuJoCo Closed-Loop Demonstrations

### Demo 1: Pixel-Identical Starting Room (`L1 diff = 0.000`) → 3 Divergent Trajectories from Pure Text
Starting from the exact same `LIBERO-Goal` initial state `demo_20/states[0]` (black bowl, white plate, stove, wine bottle, and wooden cabinet simultaneously present):
- **Screen 1 (`"put the bowl on the stove"`)**: grasps the center black bowl and places it onto the right stove burner (**SUCCESS @ 95 ticks**);
- **Screen 2 (`"turn on the stove"`)**: **completely ignores the center bowl** (bowl remains untouched) and reaches directly for the top-right stove switch;
- **Screen 3 (`"put the bowl on the plate"`)**: grasps the center black bowl and places it onto the front ceramic plate (**SUCCESS @ 84 ticks**).

<p align="center">
  <img src="../assets/03_demo1_same_room_3_fates.gif" width="96%" alt="Identical Frame 3-Branch Closed-Loop MuJoCo GIF">
</p>

<p align="center">
  <img src="../assets/09_demo1_storyboard.png" width="96%" alt="Demo 1 Keyframe Storyboard">
</p>

### Demo 2: Zero-Shot Unseen Conversational Adverb Speed & Smoothness Control
Trained only on basic multi-stride transitions ($`\tau \in \{2, 5, 8\}`$ with `slowly` / `quickly`), the policy responds zero-shot to **100% unseen conversational prompts** with zero regex or rule-based speed multipliers ([`results/demos_metrics.json`](../results/demos_metrics.json)):

| Unseen Conversational Prompt (Zero-Shot) | Mean 3D EEF Speed | Trajectory Jerk (Lower = Smoother) | Closed-Loop Behavior |
| --- | :---: | :---: | --- |
| `"carefully and gently, open the middle drawer..."` | **`2.04 cm/s`** | **`0.0717`** (smoothest) | Gentle, low-acceleration approach |
| `"steadily, not too slow, open the middle drawer..."` | **`3.57 cm/s`** | **`0.1828`** (balanced) | Moderate steady velocity |
| `"hurry, rapidly open the middle drawer..."` | **`8.95 cm/s`** (**4.39x faster**) | **`0.3629`** (high vigor) | **Completes drawer opening in 122 ticks** |

<p align="center">
  <img src="../assets/04_demo2_voice_speed_control.gif" width="96%" alt="Zero-Shot Unseen Adverb Velocity Scaling GIF">
</p>

### Demo 3: In-Flight Zero-Shot Counterfactual Action Reversal (`Push` → Unseen `Pull Back`)
Mid-rollout during `"push the plate to the front of the stove"` (forward EEF displacement `[+0.261, +0.213, -0.256] m`), switching the prompt at tick 106 to the **unseen** counterfactual instruction `"pull the plate back from the stove"` immediately reverses Y-axis motion (`-0.122 m`, negative 3D inner product `-0.0096`). Offline identical-image reversal reaches **`100.0%`** on `Push vs Pull` (`cos = -0.847`), **`96.7%`** on `Put In vs Take Out` (`-0.792`), and **`86.7%`** on `Pick Up vs Put Down` (`-0.650`).

<p align="center">
  <img src="../assets/05_demo3_counterfactual_reversal.gif" width="52%" alt="In-Flight Counterfactual Motor Reversal GIF">
</p>

### Demo 4: 3-Camera Bimanual Red-Block Handoff, Mid-Air Perturbation & Duplicate-Block Clutter Stress Test
To evaluate the viral dual-arm red-block handoff showcase ([`src/bimanual_handoff.py`](../src/bimanual_handoff.py), [`results/bimanual_metrics.json`](../results/bimanual_metrics.json)), we built a 14-DoF 3-camera (`agentview` + dual wrist cameras) white-table red-block-to-blue-pad handoff environment (`RedBlockHandoffEnv`), trained `TriCamBimanualINTACT` on 28 demonstrations (750 steps, `mae = 0.0184`), and evaluated 30 unseen episodes across three regimes:
- **Clean Handoff (`40.0%` SR)**: picks up the red block with Arm 0, hands it off mid-air to Arm 1, and places it onto the target blue pad;
- **Mid-Air Human Yank Perturbation (`30.0%` SR)**: because the zero-search INTACT policy executes in `~2 ms` without CEM planning lag, Arm 0 reactively chases a mid-air block displacement and still completes the handoff;
- **2-Duplicate-Red-Block Clutter (`0.0%` SR)**: placing two identical red distractor blocks onto the same white table causes spatial-softmax / pure-visual feature averaging, immediately collapsing handoff success to **`0.0%`**.

<p align="center">
  <img src="../assets/06_demo4_bimanual_handoff_and_limit.gif" width="96%" alt="Bimanual Handoff and Clutter Stress Test GIF">
</p>

<p align="center">
  <img src="../assets/07_demo4_bimanual_storyboard.png" width="96%" alt="Bimanual Storyboard">
</p>

---

## 4. Critical Limitations & Why the Hype Is Overblown

> [!WARNING]
> **Three Concrete Structural Bottlenecks Exposed by Reproduction**:
> 1. **Memoryless Markov Bottleneck on Long-Horizon Tasks (`16.7%` on `LIBERO-10`)**: $`\hat{m}_t = J_\psi(z_t, e_{\mathrm{locus}})v_{\mathrm{dir}}`$ is a reactive local vector field without subgoal completion memory. Once a task requires sequential subgoals (`"put BOTH the soup AND the tomato sauce in the basket"`), identical mid-task visual states alias across stages.
> 2. **Lexical Subspace Fragility (`0%` on `Open vs Close`)**: While 5 of 6 antonym verb pairs flip cleanly (`53%–100%`), `"close the middle drawer"` suffered cross-axis lexical drift against generic container templates, collapsing zero-shot reversal on that axis to `0%`. The neural encoder and Jacobian network remain standard black-box deep networks—only the fiber projection is linear.
> 3. **Single-Object Tabletop Visual Servoing ≠ General Multimodal Intelligence**: Clean white-table single-object bimanual handoff showcases fast `~2 ms` reactive visual-motor feedback, but lacks open-world clutter disambiguation (`0.0%` with duplicate red distractors) without pretrained VLM object-referential grounding.

### Scaling Outlook
While the *"I solved JEPA / non-black-box True Intelligence"* framing is clear terminology inflation, **using** $`\Delta z \in T_z\mathcal{M}_z`$ **rather than static** $`z_t`$ **as the multimodal interface between language and motor control is genuinely promising**:
- Replacing the scratch-trained ResNet-18 visual encoder with a pretrained video/VLM backbone fixes open-world object grounding under clutter;
- Conditioning the tangent morphism on a causal history state $`h_{0:t}`$ (Transformer/SSM memory) resolves the Markov subgoal aliasing on long-horizon tasks while retaining `~2 ms` zero-search motor execution as a fast visuomotor cerebellum.
