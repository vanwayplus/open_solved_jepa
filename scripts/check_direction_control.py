#!/usr/bin/env python3
"""Zero-GPU control for the 3D bidirectional `BOTH_RIGHT_3D` direction metric.

Motivation (issue #6): the archived 75.0% macro `BOTH_RIGHT_3D` score measures
end-effector displacement cosine against the positive/negative ground-truth
motion axes. It does not require contact, grip, or any object outcome. This
script checks whether that metric can be saturated by an open-loop, text-only
baseline that never sees an image or any state feedback, even when its actions
are scaled to 1%.

The baseline is a bag-of-words ridge regression trained on the *observed*
end-effector motion in `TRAIN_BIDIR` demonstrations and, at test time, repeats
one constant XYZ action for 14 steps without ever changing grip. It is a
diagnostic for the metric, NOT a matched comparison of training objectives.

Run from the repository root (Python 3.12+, NumPy only, CPU):

    python scripts/check_direction_control.py

The tables `TRAIN_BIDIR`, `TEST_PAIRS`, `OBJS`, `OBJ_BASE_Z` and the demo /
evaluation loop are read from `src/bidirectional_emergent_reversal.py` so this
control stays in sync with the archived suite. Rendering and object updates are
omitted because neither feeds back into this policy or the end-effector score.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src" / "bidirectional_emergent_reversal.py"


def literal(name: str, tree: ast.Module) -> Any:
    """Extract a module-level literal assigned to `name` without importing torch."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if isinstance(target, ast.Name) and target.id == name:
                return ast.literal_eval(node.value)
    raise KeyError(f"literal not found: {name}")


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def make_demos(seed: int, train: list, height: dict[str, float], lo: list[float], hi: list[float]) -> np.ndarray:
    """Replicate the noisy demonstration action averages from the suite."""
    r = np.random.default_rng(seed + 1)
    noise = np.random.RandomState(seed)
    noise.normal(size=(len(height) * 45 * 10, 3))  # prior play sampler
    f = np.float32
    Y = []
    for _, obj, vel in train:
        steps = []
        for _ in range(16):
            o = np.array(
                [r.uniform(-0.1, 0.1), r.uniform(-0.08, 0.08), height[obj] + r.uniform(0, 0.06)], f
            )
            d = np.array([r.uniform(-0.02, 0.02), r.uniform(-0.02, 0.02), 0.055 + r.uniform(-0.01, 0.01)], f)
            r.uniform(0.25, 0.75)  # initial grip
            q = np.clip(o + d, lo, hi)
            for _ in range(8):
                a = np.clip(np.array(vel, f) + r.normal(0, 0.05, 4).astype(f), -1, 1)
                dq = 0.018 * a[:3] + noise.normal(0, 0.001, 3).astype(f)
                end = np.clip(q + dq, lo, hi)
                steps.append((end.astype(f) - q.astype(f)) / 0.018)
                q = end
        Y.append(np.mean(steps, axis=0))
    return np.asarray(Y, float)


def score(
    seed: int,
    Y: np.ndarray,
    train: list,
    pairs: list[dict],
    height: dict[str, float],
    lo: list[float],
    hi: list[float],
    omit: bool = False,
    shuffle: bool = False,
    scale: float = 1.0,
) -> tuple[list[int], list[float]]:
    test = {p[k + "_prompt"] for p in pairs for k in ("pos", "neg")}
    idx = [i for i, (s, _, _) in enumerate(train) if not (omit and s in test)]
    vocab = sorted({w for i in idx for w in train[i][0].split()})

    def x(s: str) -> np.ndarray:
        return np.array([float(w in s.split()) for w in vocab] + [1.0])

    X = np.stack([x(train[i][0]) for i in idx])
    y = Y[idx]
    if shuffle:
        y = np.random.default_rng(seed + 77).permutation(y)
    R = np.diag([1.0] * len(vocab) + [0.0])
    W = np.linalg.solve(X.T @ X + R, X.T @ y)

    f = np.float32
    rng = np.random.default_rng(seed + 999)
    hits, mm = [], []
    for p in pairs:
        count, lengths = 0, []
        for _ in range(16):
            o = np.array(
                [rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06), height[p["obj"]] + rng.uniform(0.01, 0.04)],
                f,
            )
            start = np.clip(o + np.array([0, 0, 0.055], f), lo, hi)
            cos = []
            for k in ("pos", "neg"):
                a = np.clip((scale * (x(p[k + "_prompt"]) @ W)).astype(f), -1, 1)
                q = start.copy()
                for _ in range(14):
                    q = np.clip(q + 0.018 * a, lo, hi)
                d, v = q - start, np.array(p["v_" + k], f)
                lengths.append(1000 * np.linalg.norm(d))
                cos.append(d @ v / (np.linalg.norm(d) * np.linalg.norm(v) + 1e-8))
            count += int(min(cos) > 0.35)
        hits.append(count)
        mm.append(round(float(np.mean(lengths)), 3))
    return hits, mm


def main() -> int:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    train, pairs = literal("TRAIN_BIDIR", tree), literal("TEST_PAIRS", tree)
    height = dict(zip(literal("OBJS", tree), literal("OBJ_BASE_Z", tree)))
    lo, hi = [-0.32, -0.26, 0.06], [0.32, 0.26, 0.34]

    settings = [{}, {"omit": True}, {"shuffle": True}, {"scale": 0.01}]
    base_seed = 2026
    Y = make_demos(base_seed, train, height, lo, hi)
    results = {str(kw): score(base_seed, Y, train, pairs, height, lo, hi, **kw) for kw in settings}
    for kw in settings:
        hits, mm = results[str(kw)]
        print(f"{kw} -> hits={hits} mean_travel_mm={mm}")

    # Unshuffled text-only control saturates all four aligned pairs (64/64),
    # even with 1% action scale and after removing exact train/test prompt overlap.
    for kw in ({}, {"omit": True}, {"scale": 0.01}):
        check(sum(results[str(kw)][0][:4]) == 64, f"text-only control did not saturate 64/64 for {kw}")
    # Shuffled supervision destroys the signal, so the shortcut is language-driven.
    check(sum(results["{'shuffle': True}"][0][:4]) == 0, "shuffled baseline should score 0/64")
    # At 1% scale, the four mean net travels are ~1.3-1.8 mm: no manipulation occurs.
    check(all(m < 2.0 for m in results["{'scale': 0.01}"][1][:4]), "1% scale travel exceeded 2 mm")
    # The out-of-vocabulary orthogonal pair (raise/lower) is not solved.
    check(results["{}"][0][4] == 0, "raise/lower should stay at 0/16")

    runs = []
    for seed in range(20):
        Y = make_demos(seed, train, height, lo, hi)
        runs.append(
            [sum(score(seed, Y, train, pairs, height, lo, hi, **kw)[0][:4]) / 64 for kw in settings]
        )
    means = np.mean(runs, axis=0)
    print("Mean across seeds 0..19", means)
    check(np.isclose(means[0], 1.0) and np.isclose(means[3], 1.0), "unshuffled means should be 1.0")
    check(np.isclose(means[2], 0.05), "shuffled mean should be 0.05")
    print("PASS: BOTH_RIGHT_3D is a direction diagnostic, not an outcome metric (see issue #6).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
