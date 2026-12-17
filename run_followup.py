"""Extend the frozen 2021 IGN benchmark without modifying the original plan or results."""

import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from plan_public import REGIONS, SEEDS, order_key
from summarize_public import load_scores, resample_weights, write_csv


TASKS = ("reg", "cls")
ARMS = ("B", "A", "T")
METHODS = ("native", "native_z", "pca", "selected", "pca_int8")


def extend_plan(plan):
    train = plan["training"]["S10"]
    test = plan["test"]
    if (len(train), len(test)) != (2511, 581) or len(set(train + test)) != 3092:
        raise ValueError("Expected the original 2,511 training and 581 disjoint test patches.")
    if any("_2021_" not in name for name in train + test):
        raise ValueError("Expected the same-year 2021 plan.")
    regional = {region: [name for name in train if name.startswith(region + "_")]
                for region in REGIONS}
    if any(not group for group in regional.values()) or sum(map(len, regional.values())) != len(train):
        raise ValueError("Training patches do not match the frozen departmental strata.")
    training = dict(plan["training"])
    for seed in SEEDS:
        ordered = [sorted(regional[region], key=lambda name: order_key(seed, name)) for region in REGIONS]

        def subset(budget):
            return [name for group in ordered for name in group[:math.ceil(len(group) * budget / 100)]]

        for budget in (10, 25, 50):
            if subset(budget) != training[f"S10_{budget}_{seed}"]:
                raise ValueError(f"Cannot reproduce the frozen {budget}% training list for seed {seed}.")
        training[f"S10_20_{seed}"] = subset(20)
    runs = [("labels", task, seed, arm, f"S10_20_{seed}")
            for task, seed, arm in product(TASKS, SEEDS, ARMS)]
    return {**plan, "training": training, "runs": runs}


class PixelRepresentation:
    """Fit channel transforms to sampled training pixels, with fixed-width model input."""

    rank = 32

    def __init__(self, samples, targets):
        from warnings import catch_warnings, simplefilter

        with catch_warnings():
            simplefilter("ignore", RuntimeWarning)
            self.medians = np.nan_to_num(np.nanmedian(samples, axis=1))
        filled = np.where(np.isfinite(samples), samples, self.medians[:, None])
        self.mean = filled.mean(axis=1)
        std = filled.std(axis=1)
        self.scale = np.where(std > 1e-8, std, 1)
        z = ((filled - self.mean[:, None]) / self.scale[:, None]).T
        if self.rank >= z.shape[1] or self.rank >= len(z):
            raise ValueError("Insufficient training observations or channels for PCA and selection.")
        _, directions = np.linalg.eigh(z.T.astype(np.float64) @ z)
        self.basis = directions[:, -self.rank:][:, ::-1].astype(np.float32, order="C")
        association = z.T @ (targets - targets.mean())
        self.indices = np.argsort(-np.abs(association), kind="stable")[:self.rank]
        step = np.max(np.abs(z @ self.basis), axis=0) / 127
        self.step = np.where(step > 0, step, 1)

    def apply(self, rows, method):
        x = np.where(np.isfinite(rows), rows, self.medians)
        if method == "native":
            return x
        z = (x - self.mean) / self.scale
        if method == "native_z":
            return z
        if method == "selected":
            return z[:, self.indices]
        projected = z @ self.basis
        if method == "pca":
            return projected
        if method != "pca_int8":
            raise ValueError(f"Unknown representation method {method}")
        quantized = np.rint(np.clip(projected / self.step, -127, 127)).astype(np.int8)
        return quantized.astype(np.float32) * self.step


def summarize(args, original, extended):
    weights, groups = resample_weights(original, 2000)
    if weights.shape[1] != 30:
        raise ValueError("Expected the fixed 30 test blocks.")
    scores, _ = load_scores(args.original_runs, original, weights, groups)
    additions, rows = load_scores(args.output / "label20", extended, weights, groups)
    contrasts = []
    for task, arm in product(TASKS, ARMS[1:]):
        pairs = []
        for seed in SEEDS:
            key = f"S10_20_{seed}"
            at_20 = additions[task, seed, arm, key] - additions[task, seed, "B", key]
            at_100 = scores[task, seed, arm, "S10"] - scores[task, seed, "B", "S10"]
            pairs.append((at_20, at_20 - at_100))
        for label, values in zip(("gain_at_20", "change_20_vs_100"), np.moveaxis(np.array(pairs), 1, 0)):
            center = values.mean(axis=0)
            lo, hi = np.quantile(center[1:], (.025, .975))
            contrasts.append(dict(task=task, arm=arm, contrast=label, difference=center[0],
                                  low95=lo, high95=hi, blocks=weights.shape[1]))
    write_csv(args.output / "label20_scores.csv", rows)
    write_csv(args.output / "label20_contrasts.csv", contrasts)


def summarize_regression(args, plan):
    weights, groups = resample_weights(plan, 2000)
    if weights.shape[1] != 30:
        raise ValueError("Expected the fixed 30 test blocks.")
    scores, rows = load_scores(args.original_runs, plan, weights, groups)
    rows = [row for row in rows if row["task"] == "reg" and row["arm"] == "B" and row["split"] == "S10"]
    scores = {("B", "native_z", seed): scores["reg", seed, "B", "S10"] for seed in SEEDS}
    for arm, method in product(ARMS[1:], METHODS):
        specs = [("features", "reg", seed, arm, "S10") for seed in SEEDS]
        folder = args.output / "representation_regression" / method
        for _, _, seed, _, _ in specs:
            path = folder / f"reg_{arm}_S10_{seed}" / "metrics.json"
            report = json.loads(path.read_text())
            if report["representation"] != {"method": method, "rank": PixelRepresentation.rank}:
                raise ValueError(f"Mismatched representation in {path}.")
        added, added_rows = load_scores(folder, {**plan, "runs": specs}, weights, groups)
        for seed in SEEDS:
            scores[arm, method, seed] = added["reg", seed, arm, "S10"]
        rows.extend({**row, "method": method} for row in added_rows)

    contrasts = []
    for arm, method in product(ARMS[1:], METHODS):
        refs = [("B", "native_z")]
        if method != "native_z":
            refs.append((arm, "native_z"))
        if method in ("selected", "pca_int8"):
            refs.append((arm, "pca"))
        for ref_arm, ref_method in refs:
            paired = np.stack([scores[arm, method, seed] - scores[ref_arm, ref_method, seed]
                               for seed in SEEDS])
            delta = paired.mean(axis=0)
            lo, hi = np.quantile(delta[1:], (.025, .975))
            contrasts.append(dict(arm=arm, method=method, reference_arm=ref_arm, reference_method=ref_method,
                                  rmse_reduction=delta[0], low95=lo, high95=hi, blocks=weights.shape[1],
                                  seed_sd=paired[:, 0].std(ddof=1)))
    write_csv(args.output / "representation_regression_scores.csv", rows)
    write_csv(args.output / "representation_regression_contrasts.csv", contrasts)


def run_gpu(args, original, extended):
    import torch

    from train_public import run, training_pixels

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("The added CNN runs require a CUDA device.")
    corpus = args.corpus or Path(original["corpus"])
    required = set(original["training"]["S10"] + original["validation"] + original["test"])
    missing = [name for name in sorted(required) if not (corpus / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} frozen patches missing, including {missing[0]}")
    args.steps, args.eval_every, args.effective_batch, args.smoke = 12000, 200, 8, False
    root = args.output

    def run_one(plan, spec, target, representation=None):
        _, task, seed, arm, split = spec
        args.output = target
        metrics = target / f"{task}_{arm}_{split}_{seed}" / "metrics.json"
        if metrics.is_file():
            result = json.loads(metrics.read_text())
            expected = {"method": representation[0], "rank": representation[1].rank} if representation else None
            if (result["run"], result["test"], result["steps"], result.get("representation"),
                result.get("plan_sha256")) != (
                    list(spec), plan["test"], args.steps, expected, args.plan_sha256):
                raise ValueError(f"Mismatched existing output {metrics}.")
            return
        run(args, plan, spec, device, representation)

    if args.stage == "labels":
        for spec in extended["runs"]:
            run_one(extended, spec, root / "label20")
        return
    for arm in ARMS[1:]:
        samples, targets = training_pixels([corpus / name for name in original["training"]["S10"]], arm, "building")
        transform = PixelRepresentation(samples, targets)
        del samples, targets
        for method, seed in product(METHODS, SEEDS):
            spec = ("features", "reg", seed, arm, "S10")
            run_one(original, spec, root / "representation_regression" / method, (method, transform))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "labels", "representation-regression", "summarize-labels",
                                          "summarize-regression"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--original-runs", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--microbatch", type=int, default=2, choices=(1, 2, 4, 8))
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    original = json.loads(raw)
    extended = extend_plan(original)
    args.plan_sha256 = sha256(raw).hexdigest()
    if args.stage == "inspect":
        print(json.dumps({"plan_sha256": args.plan_sha256, "test": len(original["test"]),
                          "label20_train": {seed: len(extended["training"][f"S10_20_{seed}"]) for seed in SEEDS},
                          "label20_fits": len(extended["runs"]), "regression_representation_fits": 30}, indent=2))
        return
    if args.output is None:
        parser.error("--output is required.")
    if args.stage.startswith("summarize") and args.original_runs is None:
        parser.error("--original-runs is required for paired contrasts.")
    if args.stage == "summarize-labels":
        summarize(args, original, extended)
    elif args.stage == "summarize-regression":
        summarize_regression(args, original)
    else:
        run_gpu(args, original, extended)


if __name__ == "__main__":
    main()
