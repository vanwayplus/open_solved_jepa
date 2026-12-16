# What this repo does, and what its evidence supports

This is a plain-language map of the code and the archived results. It describes `main` at `fe5a803` on 2026-12-15. The review read the shipped code, checked the JSON arithmetic, and ran a small CPU-only portability check. It did not retrain a model or rerun a simulation.

## What the project is

`open_solved_jepa` is an independent, unofficial reconstruction of a method called "Platonic INTACT" or `siglip_cka_delta_hybrid`. It is not the original author's code or weights. It is also not evidence that JEPA is solved.

The project implements a small visuomotor policy for four LIBERO manipulation suites. A second experiment runs a separate bimanual red-block handoff task in robosuite. The repository ships Python source, a static blog, rendered media, and archived JSON aggregates. It does not ship training data, checkpoints, run logs, or the SADL code it imports.

## How the model works

- **Inputs.** At each control step the main policy gets two 128 by 128 camera images, a 12-dimensional proprioceptive vector, and the previous five 7-dimensional actions.
- **State encoder.** A truncated ImageNet-pretrained ResNet-18 processes the two camera views. A spatial softmax and a pooled feature map are combined with the proprioceptive embedding, then projected to a 256-dimensional latent state `z_t`. The backbone is fine-tuned, not trained from random weights.
- **Auxiliary predictor.** An action encoder and an autoregressive transformer predict future latent states from past states and action chunks. The predictor is used during training and validation. `act_direct` does not call it at inference.
- **Language path.** A frozen SigLIP text model embeds the instruction. `W_lex`, a 768 by 7 matrix fitted by ridge regression on synthetic verb-pair templates and static scenes, supplies six polarity coordinates and one tempo coordinate. The action subspace is projected out of the text embedding to leave a residual "locus". A small MLP conditioned on stop-gradient `z_t` maps the locus and polarity into a 256-dimensional predicted latent displacement. The tempo coordinate adjusts its norm.
- **Action head.** The SADL `IntentActionActor` receives four slots: `z_t`, the predicted displacement, their element-wise product, and an embedding of the previous action chunk. It emits a 5 by 7 action chunk in one pass. Deployment replans every five control steps and uses the current frame and previous chunk. There is no task-history state in that path.
- **Training signal.** The `platonic_intact` objective combines local, goal, and reversed action-chunk loss; a tangent loss between predicted text-conditioned displacement and the observed latent change; and SADL/SIGReg regularizers. The tangent loss contains cosine, SmoothL1 on vectors and norms, linear CKA, a text-fiber CKA term, and an adjacent-row cosine term. The code uses weights that differ from the function defaults.

The words "tangent", "bundle", and "physical manifold" describe the design. The evaluator does not test that the latent space is a mathematical manifold or that the Jacobian-like MLP is a true derivative.

## How the experiments run

- **Data.** Four suites have ten HDF5 task files each under `./data`. For each task the loader sorts demos and uses the first 20 for training and the next four for validation. Proprioceptive normalization uses training episodes only.
- **Training windows.** Each sample contains six frames built from a start frame, an action chunk, and a goal frame. Training draws the normal five-step window 70% of the time, a two-step "slow" window 15% of the time, and an eight-step "fast" window 15% of the time. Reversed action chunks are synthesized by reversing and negating the recorded chunk. They are not recorded inverse demonstrations.
- **Closed-loop evaluation.** `eval_mujoco.py` resets a LIBERO task, runs a policy, and reads `env.check_success()` after each tick. The archived runs contain three rollouts per task for 40 tasks, or 120 rollouts per model. Three methods are stored, so the tables cover 360 rollouts. The rollouts use demonstrations after the training split, but the tasks themselves are in training.
- **Offline alignment.** `eval_offline.py` compares the predicted 256-dimensional displacement with `z_{t+5} - z_t` on validation episodes. `val_cos` is their mean cosine. Linear CKA is computed on the pooled predicted and observed tangent vectors.
- **Retrieval.** R@1 scores ten instructions within the same suite against the true future latent displacement. It is not 40-way retrieval and not image-to-text retrieval.
- **Counterfactual probes.** The reversal check selects 30 state and action-history probes in each of six category pairs. It feeds an opposite-verb prompt with the same image and history. A "motor reversal" means the predicted chunks point in opposite directions, measured by cosine. It is an offline direction test, not a successful robot action.
- **Adverb check.** The held-out check applies four slow/fast prompt pairs to one validation episode from each of 40 tasks. A trial counts only when both predictions resemble the unmodified prompt prediction and the fast action vector is at least 1.03 times the magnitude of the slow one. It reports 160 prompt comparisons over 40 episodes.
- **Bimanual task.** `bimanual_handoff.py` trains a separate task-tangent policy on demonstrated handoffs. The perturbation displaces the block at tick 12 and holds its pose through a scripted constraint. The evaluation averages success over ten seeds for each of three conditions.

## What the archived results show

`python scripts/verify_claims.py` recomputes the following numbers from the archived JSON. It checks arithmetic and local links. It cannot verify that the stated training runs happened, that the protocol was followed, or that a causal explanation is true.

### LIBERO success rates

| Method | Train demos per task | Spatial | Object | Goal | LIBERO-10 | 40-task macro | Episodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `platonic_intact` | 20 | 63.3% | 73.3% | 53.3% | 16.7% | 51.7% | 62/120 |
| `platonic_intact` | 10 | 70.0% | 73.3% | 66.7% | 20.0% | 57.5% | 69/120 |
| `frame_align` | 20 | 36.7% | 6.7% | 20.0% | 6.7% | 17.5% | 21/120 |
| `visual_intact` | 20 | 40.0% | 40.0% | 56.7% | 16.7% | 38.3% | 46/120 |

The suite means and macro averages follow from the stored per-task rates. Each task rate is a multiple of one third, which fits three rollouts per task. The archive contains no episode-level rows, so these counts are inferred from the task averages.

The 51.7% versus 17.5% comparison is a comparison of two training recipes. `frame_align` uses different SADL/SIGReg weights and different loss weights. It does not isolate one factor. The 10-shot run has 69 successes and the 20-shot run has 62. The 10-shot run wins 10 tasks, the 20-shot run wins 11, and 19 tie. The archived forensic JSON summarizes one run per budget. It has no per-channel history, intervention, or repeat seeds, so it does not establish that a BatchNorm running variance spike caused the gap or that LayerNorm or EMA fixes it.

### Latency and parameters

The README previously reported 1.83 ms eager latency, 0.48 ms with CUDA graphs, and 545 Hz. The shipped source has no CUDA graph path and no benchmark that produces those figures. The stored `mean_plan_latency_ms` is the mean of a timer around the model planning call plus a CUDA synchronize every fifth step. It excludes observation generation and `env.step()`.

Across the 20-shot result files, suite means range from 32.71 to 35.46 ms. The three mode-level averages are 34.00, 34.17, and 34.38 ms. The stored 10-shot Platonic run has suite means from 3.66 to 4.10 ms, or 3.89 ms for the run. The repository gives no explanation for the 8.8-fold difference between those runs, and no artifact records the GPU.

A static count agrees with the rounded figures of roughly 15.29 million gradient-receiving parameters for `platonic_intact` and 10.28 million parameters executed at inference. All parameters have `requires_grad=True` and the optimizer receives all of them. The 15.29 million figure excludes parameters that receive no gradient in that mode. No shipped script computes or records either count.

### Offline alignment and language probes

| Check | Archived value | What it covers |
| --- | ---: | --- |
| Tangent cosine | 0.738 | Mean cosine between predicted and observed five-step latent changes |
| Linear CKA | 0.723 | Relational similarity over pooled predicted and observed latent changes |
| R@1, all suites | 91.9% | Ten-way within-suite instruction identification with the true future displacement |
| R@1, LIBERO-Goal | 100% | Ten-way within-suite instruction identification |
| Motor reversal | 120/180, 66.7% | Offline predicted action chunks point in opposite directions |
| Latent reversal | 150/180, 83.3% | Offline predicted displacements point in opposite directions |
| Open/Close motor and latent reversal | 0/30, 0% | This one opposite-verb category fails both tests |
| Offline adverb scaling accuracy | 26/160, 16.25% | Four prompt pairs on one validation episode per task |
| Offline fast/slow motor speed ratio | 0.997 | Ratio of predicted action-vector norms |

The reversal candidate pool contains the validation episodes plus the first 120 training episodes. The aggregate JSON does not identify which candidates were selected. `W_lex` is fitted from labeled opposite-verb templates that cover the tested pairs. The reversal result is therefore not a clean held-out test of new verb meaning. The actual saved value is a sign test, not a task success rate.

The speed headline comes from a different check. A live demo runs three prompts on one task and stores mean speeds of 2.04, 3.57, and 8.95 cm/s. That gives the reported 4.39-fold ratio, but the slow and steady runs both hit the 340-tick limit and fail. Only the fast run succeeds, at 122 ticks. Mean speed over different horizons and outcomes is not controlled tempo evidence. The systematic offline check above reports only 16.25% passing trials and a mean motor ratio of 0.997. The repository does not support general zero-shot speed control.

### Bimanual and other visuals

The bimanual JSON contains three floats: 0.4 for the clean table, 0.3 for the scripted perturbation, and 0.0 for duplicate blocks. The code averages ten binary outcomes per condition and writes only these means. No per-seed rows, logs, or checkpoints are published. Success requires the target near the pad and the left arm away. It does not verify a handoff, a right-arm grasp, or pad contact. The "human yank" is a scripted pose constraint, not contact measured from a person.

The same-room demo records two successes and one failure. The middle instruction, "turn on the stove", fails after 220 ticks. The prompt-switch demo records a forward-to-reverse displacement dot product of -0.0096, which is close to orthogonal. It records no post-switch task success. The training-convergence image labels a final `val_cos` of 0.783, while the archived evaluation JSON records 0.738. No saved history explains the difference.

## What runs from a fresh checkout

With CPU-only Python and the packages already on the audit machine, all ten Python files compiled under Python 3.11 and 3.14. `scripts/verify_claims.py` runs with the standard library. `plot_results.py --help` launches from a temporary working directory. The other entry points fail before their help text:

- `third_party/SADL` is absent, so importing the model or loss code fails with `ModuleNotFoundError: No module named 'module'`.
- `eval_mujoco.py` imports `libero`, which is not in `requirements.txt`, and fails before running.
- `bimanual_handoff.py` imports `timm` and `robosuite`, which are not installed in that environment.
- No environment had a CUDA-enabled PyTorch build. The code hard-codes CUDA and requires a GPU for its autocast paths.
- The clone has no `data/`, `runs/`, `.pt` checkpoints, `third_party/`, tests, or CI workflow.

The original quick start also omitted LIBERO installation and dataset acquisition. It used Linux-style environment syntax and did not pass the 10-shot output directory to evaluation. Missing checkpoints are skipped by `eval_offline.py`, so it can write an empty result and still exit without evaluating.

To reproduce the experiments, you need the LIBERO package and assets, the 40 HDF5 task files in the loader's layout, a pinned SADL checkout, a CUDA-enabled PyTorch environment plus `timm`, `robosuite`, `mujoco`, and `h5py`, and trained checkpoints from your own runs. Use only checkpoints you trust: several scripts call `torch.load(..., weights_only=False)`.

## What would make the main claims credible

1. Publish checkpoints, exact commands, seeds, software versions, training histories, and per-episode or per-trial rows. Add scripts that produce every reported table and image.
2. Reconcile the 1.83 ms and 0.48 ms numbers with the 34.38 ms and 3.89 ms stored planner timings. Define exactly what each timer includes.
3. Repeat training and evaluation across seeds. Use confidence intervals grouped by task and report all runs.
4. Match parameters, regularizers, losses, and tuning before treating the static-alignment comparison as a single-factor ablation.
5. Evaluate reversals on held-out instructions and states where the lexical axes were not fitted to the test verbs. Score task-relevant counterfactual success, not only the sign of an action dot product.
6. Evaluate adverbs on multiple states and seeds with matched horizons, and count only successful runs when comparing speed.
7. Repeat bimanual training and evaluation. Publish seed-level rows and test whether the perturbation or distractor effect is caused by feature averaging rather than assuming it.

Until that evidence exists, report the LIBERO, alignment, reversal, adverb, and bimanual figures as author-reported archived aggregates. Do not present them as independently reproduced results.
