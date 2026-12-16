#!/usr/bin/env python3
"""Recompute archived result numbers and check local Markdown links.

This script checks internal arithmetic only. It does not rerun training or
simulation, and it cannot establish how the archived JSON files were produced.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
MIRRORS = (
    ("results/mujoco_closedloop.json", "benchmarks/01_libero_40/v0_20shot_closedloop.json"),
    ("results/offline_eval.json", "benchmarks/02_unseen_language/v0_unseen_verb_adverb.json"),
    ("results/demos_metrics.json", "benchmarks/02_unseen_language/v0_live_demos.json"),
    ("results/bimanual_metrics.json", "benchmarks/03_bimanual_stress_test/bimanual_yank_clutter.json"),
)
MARKDOWN_FILES = (
    "README.md",
    "benchmarks/README.md",
    "docs/WHAT_THIS_REPO_DOES.md",
    "docs/TECHNICAL_REPORT.md",
    "docs/FAQ_CN.md",
)
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_LINK = re.compile(r"<(?:a|img)\b[^>]*?\b(?:href|src)=\"([^\"]+)\"", re.IGNORECASE)


class VerificationError(RuntimeError):
    """An archived result or local link failed its deterministic check."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def close(left: float, right: float, tolerance: float = 1e-9) -> bool:
    return math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance)


def load_json(relative_path: str) -> object:
    with (ROOT / relative_path).open(encoding="utf-8") as handle:
        return json.load(handle)


def digest(relative_path: str) -> str:
    return hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()


def verify_mirrors() -> int:
    for result_path, benchmark_path in MIRRORS:
        require(
            digest(result_path) == digest(benchmark_path),
            f"mirrored files differ: {result_path} and {benchmark_path}",
        )
    return len(MIRRORS)


def verify_closed_loop(relative_path: str, modes: tuple[str, ...]) -> dict[str, dict[str, object]]:
    data = load_json(relative_path)
    assert isinstance(data, dict)
    require(set(data) == set(modes), f"{relative_path}: unexpected modes")

    results: dict[str, dict[str, object]] = {}
    for mode in modes:
        model = data[mode]
        require(isinstance(model, dict), f"{relative_path}: {mode} is not an object")
        suites = model["suites"]
        tasks = model["per_task"]
        require(isinstance(suites, dict) and isinstance(tasks, list), f"{mode}: malformed results")
        require(set(suites) == set(SUITES), f"{relative_path}: {mode} has unexpected suites")
        require(len(tasks) == 40, f"{relative_path}: {mode} must contain 40 tasks")

        tasks_by_suite = {suite: [] for suite in SUITES}
        for task in tasks:
            suite = task["suite"]
            task_id = task["task_id"]
            sr = float(task["sr"])
            require(suite in tasks_by_suite, f"{relative_path}: unknown suite {suite}")
            require(0.0 <= sr <= 1.0, f"{relative_path}: invalid success rate for {suite}/{task_id}")
            require(
                close(sr * 3.0, round(sr * 3.0), tolerance=1e-6),
                f"{relative_path}: {mode} {suite}/{task_id} is not a three-rollout average",
            )
            tasks_by_suite[suite].append(task_id)

        for suite in SUITES:
            task_ids = sorted(tasks_by_suite[suite])
            require(
                task_ids == list(range(10)),
                f"{relative_path}: {mode}/{suite} task ids are not 0 through 9",
            )
            suite_sr = float(suites[suite]["sr"])
            successes = sum(round(float(task["sr"]) * 3.0) for task in tasks if task["suite"] == suite)
            computed_sr = successes / (10 * 3)
            require(close(computed_sr, suite_sr), f"{relative_path}: {mode}/{suite} mean does not match")

        macro = sum(float(suites[suite]["sr"]) for suite in SUITES) / len(SUITES)
        require(
            close(macro, float(model["overall_macro_sr"])),
            f"{relative_path}: {mode} macro average does not match its suites",
        )
        successes = sum(round(float(task["sr"]) * 3.0) for task in tasks)
        episodes = sum(int(suites[suite]["n_episodes"]) for suite in SUITES)
        require(episodes == 120, f"{relative_path}: {mode} episode count is not 120")
        require(
            all(int(suites[suite]["n_episodes"]) == 30 for suite in SUITES),
            f"{relative_path}: {mode} suite episode counts are not 30",
        )
        latency = sum(float(suites[suite]["mean_plan_latency_ms"]) for suite in SUITES) / len(SUITES)
        results[mode] = {
            "macro": macro,
            "successes": successes,
            "episodes": episodes,
            "latency_ms": latency,
        }
        print(
            f"{relative_path}: {mode} {successes}/{episodes} "
            f"({macro:.3%} macro), suite-mean planner latency {latency:.2f} ms"
        )
    return results


def verify_shot_difference(
    twenty_shot: dict[str, dict[str, object]],
    ten_shot: dict[str, dict[str, object]],
) -> None:
    require(
        "platonic_intact" in twenty_shot and "platonic_intact" in ten_shot,
        "missing platonic_intact results for the shot comparison",
    )
    twenty = int(twenty_shot["platonic_intact"]["successes"])
    ten = int(ten_shot["platonic_intact"]["successes"])
    require(twenty == 62 and ten == 69, "unexpected Platonic success totals")

    data_20 = load_json("benchmarks/01_libero_40/v0_20shot_closedloop.json")
    data_10 = load_json("benchmarks/01_libero_40/v0_10shot_closedloop.json")
    assert isinstance(data_20, dict) and isinstance(data_10, dict)
    tasks_20 = {(task["suite"], task["task_id"]): task["sr"] for task in data_20["platonic_intact"]["per_task"]}
    tasks_10 = {(task["suite"], task["task_id"]): task["sr"] for task in data_10["platonic_intact"]["per_task"]}
    require(tasks_20.keys() == tasks_10.keys(), "20-shot and 10-shot task sets differ")
    wins_20 = sum(tasks_20[key] > tasks_10[key] for key in tasks_20)
    wins_10 = sum(tasks_10[key] > tasks_20[key] for key in tasks_20)
    ties = len(tasks_20) - wins_20 - wins_10
    require((wins_20, wins_10, ties) == (11, 10, 19), "unexpected per-task win counts")
    print(f"Platonic 10-shot vs 20-shot: 69/120 vs 62/120, task wins {wins_10}-{wins_20}, {ties} tied")


def verify_offline() -> None:
    data = load_json("results/offline_eval.json")
    assert isinstance(data, dict)
    platonic = data["platonic_intact"]
    alignment = platonic["alignment"]
    print(
        "Offline alignment: "
        f"cosine {alignment['val_tangent_cos']:.6f}, CKA {alignment['val_tangent_cka']:.6f}, "
        f"R@1 {alignment['retrieval_r1_all_suites']:.5f}"
    )

    reversal = platonic["counterfactual_reversal"]
    categories = reversal["categories"]
    require(len(categories) == 6, "expected six reversal categories")
    require(all(int(item["n"]) == 30 for item in categories.values()), "expected 30 states per reversal category")
    for metric, overall_key in (
        ("motor_reversal_rate", "overall_motor_reversal_rate"),
        ("latent_reversal_rate", "overall_latent_reversal_rate"),
    ):
        hits = sum(round(int(item["n"]) * float(item[metric])) for item in categories.values())
        observed = float(reversal[overall_key])
        require(close(hits / 180.0, observed), f"reversal aggregate mismatch for {overall_key}")
        print(f"Counterfactual {metric}: {hits}/180 = {observed:.3%}")

    adverb = platonic["unseen_adverb_scaling"]
    trials = int(adverb["num_trials"])
    accuracy = float(adverb["unseen_adverb_scaling_accuracy"])
    hits = round(accuracy * trials)
    require(trials == 160, "unexpected adverb trial count")
    require(close(hits / trials, accuracy), "adverb success count is not integral")
    print(
        f"Offline adverb scaling: {hits}/{trials} = {accuracy:.3%}, "
        f"motor-speed ratio {adverb['mean_fast_to_slow_motor_speed_ratio']:.5f}"
    )


def verify_leaderboard() -> None:
    data = load_json("benchmarks/leaderboard.json")
    assert isinstance(data, dict)
    spec = data["spec_comparison"]["v0_reconstructed_original"]
    require(spec["isolated_gpu_latency_eager_ms"] is None, "unsupported eager latency must stay null")
    require(spec["isolated_gpu_latency_cudagraph_ms"] is None, "unsupported CUDA Graph latency must stay null")
    require(spec["control_hz_eager"] is None, "unsupported control rate must stay null")
    planner = spec["planner_latency_ms"]
    require(close(float(planner["v0_20shot_platonic_suite_mean"]), 34.38, tolerance=0.01), "wrong 20-shot planner latency")
    require(close(float(planner["v0_10shot_platonic_suite_mean"]), 3.89, tolerance=0.01), "wrong 10-shot planner latency")
    print("Leaderboard unsupported latency fields are null; archived planner means are recorded")


def verify_demos() -> None:
    data = load_json("results/demos_metrics.json")
    assert isinstance(data, dict)

    demo_1 = data["demo1_identical_frame_branching"]
    branches = demo_1["branches"]
    require([branch["success"] for branch in branches] == [True, False, True], "unexpected demo 1 outcomes")
    print(
        "Same-room branches: "
        + ", ".join(f"{branch['steps']} ticks {'success' if branch['success'] else 'failure'}" for branch in branches)
    )

    demo_2 = data["demo2_unseen_adverb_speed"]
    by_label = {entry["label"].split(" /")[0]: entry for entry in demo_2}
    require(set(by_label) == {"Slow", "Steady", "Fast"}, "unexpected demo 2 labels")
    require([by_label[label]["success"] for label in ("Slow", "Steady", "Fast")] == [False, False, True], "unexpected demo 2 outcomes")
    require([by_label[label]["steps"] for label in ("Slow", "Steady", "Fast")] == [340, 340, 122], "unexpected demo 2 horizons")
    ratio = float(by_label["Fast"]["mean_speed_cms"]) / float(by_label["Slow"]["mean_speed_cms"])
    print(
        f"Live adverb demo: {by_label['Slow']['mean_speed_cms']} to {by_label['Fast']['mean_speed_cms']} cm/s "
        f"({ratio:.2f}x); only the fastest run succeeded"
    )

    demo_3 = data["demo3_live_reversal"]
    forward = demo_3["eef_disp_forward_m"]
    reverse = demo_3["eef_disp_reversal_m"]
    dot_product = sum(left * right for left, right in zip(forward, reverse, strict=True))
    require(close(dot_product, float(demo_3["forward_vs_reversal_3d_dot"]), 1e-5), "demo 3 dot product mismatch")
    print(f"Prompt-switch demo displacement dot product: {dot_product:.5f}")


def verify_bimanual() -> None:
    data = load_json("results/bimanual_metrics.json")
    assert isinstance(data, dict)
    values = list(data.values())
    require(len(values) == 3 and all(isinstance(value, (int, float)) for value in values), "malformed bimanual rates")
    require(all(0.0 <= float(value) <= 1.0 for value in values), "bimanual rate outside [0, 1]")
    print("Bimanual aggregate rates: " + ", ".join(f"{key}={value}" for key, value in data.items()))
    print("Bimanual per-episode rows: not published, so rates cannot be recomputed from this file")


def local_targets(relative_path: str) -> set[str]:
    path = ROOT / relative_path
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8")
    targets = set(MARKDOWN_LINK.findall(text)) | set(HTML_LINK.findall(text))
    local: set[str] = set()
    for target in targets:
        if target.startswith(("#", "http://", "https://", "mailto:")):
            continue
        target = unquote(target.split("#", 1)[0].split("?", 1)[0])
        if target:
            local.add(target)
    return local


def verify_local_links() -> int:
    checked = 0
    for relative_path in MARKDOWN_FILES:
        source = ROOT / relative_path
        if not source.exists():
            continue
        for target in sorted(local_targets(relative_path)):
            candidate = (source.parent / target).resolve()
            require(candidate.exists(), f"broken local link in {relative_path}: {target}")
            checked += 1
    print(f"Local Markdown links and HTML asset links: {checked} checked")
    return checked


def main() -> int:
    try:
        mirrors = verify_mirrors()
        print(f"Mirrored result files: {mirrors} pairs are byte-identical")
        twenty_shot = verify_closed_loop(
            "benchmarks/01_libero_40/v0_20shot_closedloop.json",
            ("visual_intact", "frame_align", "platonic_intact"),
        )
        ten_shot = verify_closed_loop(
            "benchmarks/01_libero_40/v0_10shot_closedloop.json",
            ("platonic_intact",),
        )
        verify_shot_difference(twenty_shot, ten_shot)
        verify_offline()
        verify_leaderboard()
        verify_demos()
        verify_bimanual()
        verify_local_links()
    except (OSError, KeyError, TypeError, ValueError, VerificationError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1

    print("PASS: archived aggregates are internally consistent.")
    print("This does not verify training runs, latency claims, or causal explanations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
