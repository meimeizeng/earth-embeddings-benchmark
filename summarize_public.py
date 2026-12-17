"""Summarize matched benchmark contrasts and paired spatial-bootstrap intervals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from plan_public import SEEDS


def utility(task, sums):
    if task == "reg":
        return -np.sqrt(sums[..., 0] / sums[..., 1])
    if task == "seg":
        tp, fp, fn = np.moveaxis(sums, -1, 0)
        return tp / np.maximum(tp + fp + fn, 1)
    tp, fp, fn = np.moveaxis(sums, -2, 0)
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean(axis=-1)


def resample_weights(plan, draws):
    groups = {}
    for patch in plan["test"]:
        key = plan["test_regions"][patch], tuple(plan["test_blocks"][patch])
        groups.setdefault(key, []).append(patch)
    keys = list(groups)
    rng = np.random.default_rng(11023)
    weights = np.zeros((draws + 1, len(keys)), np.int16)
    weights[0] = 1
    for region in sorted({r for r, _ in keys}):
        indices = np.array([i for i, (r, _) in enumerate(keys) if r == region])
        weights[1:, indices] = rng.multinomial(len(indices), np.repeat(1 / len(indices), len(indices)), size=draws)
    mapping = {p: i for i, key in enumerate(keys) for p in groups[key]}
    return weights, [mapping[p] for p in plan["test"]]


def contrasts(product, temporal):
    yield "substitution", [(product, "S10", 1), ("B", "S10", -1)]
    yield "augmentation", [("B" + product, "S10", 1), ("B", "S10", -1)]
    for budget in (10, 25, 50):
        split = f"S10_{budget}_{{seed}}"
        yield f"label_{budget}_vs_100", [(product, split, 1), ("B", split, -1),
                                         (product, "S10", -1), ("B", "S10", 1)]
    for a, b in (("S10", "R"), ("S0", "R"), ("S10", "S0")):
        yield f"space_{a}_vs_{b}", [(product, a, 1), ("B", a, -1), (product, b, -1), ("B", b, 1)]
    if temporal:
        yield "time_early_vs_same_year", [(product, "early", 1), ("B", "early", -1),
                                           (product, "same_year", -1), ("B", "same_year", 1)]


def load_scores(runs, plan, weights, patch_group):
    scores, rows = {}, []
    for exp, task, seed, arm, split in plan["runs"]:
        path = runs / f"{task}_{arm}_{split}_{seed}" / "metrics.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text())
        if result["run"] != [exp, task, seed, arm, split] or result["test"] != plan["test"]:
            raise ValueError(f"Mismatched plan or test rows in {path}.")
        if result["steps"] != 2000:
            continue
        stats = np.array(result["patch_stats"], dtype=np.float64)
        block_sums = np.zeros((weights.shape[1], *stats.shape[1:]), np.float64)
        np.add.at(block_sums, patch_group, stats)
        scores[task, seed, arm, split] = utility(task, np.tensordot(weights, block_sums, axes=1))
        rows.append({"experiment": exp, "task": task, "seed": seed, "arm": arm, "split": split,
                     "n_train": result["n_train"], "n_test": result["n_test"], **result["metrics"]})
    return scores, rows


def paired_rows(scores, temporal, nblocks):
    for task in ("seg", "reg", "cls"):
        for product in ("A", "T"):
            for label, arms in contrasts(product, temporal):
                values = []
                for seed in SEEDS:
                    matched = [(scores.get((task, seed, arm, split.format(seed=seed))), sign)
                               for arm, split, sign in arms]
                    if any(v is None for v, _ in matched):
                        break
                    values.append(sum(sign * v for v, sign in matched))
                if len(values) != len(SEEDS):
                    continue
                values = np.asarray(values) * 100
                pooled = values.mean(axis=0)
                low, high = np.percentile(pooled[1:], [2.5, 97.5])
                yield {"task": task, "product": product, "contrast": label, "gain_pp": pooled[0],
                       "ci_low": low, "ci_high": high, "seed_sd": values[:, 0].std(ddof=1), "n_blocks": nblocks}


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("plan.json"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("summary"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    weights, patch_group = resample_weights(plan, 2000)
    if weights.shape[1] < 10:
        raise ValueError("Need at least ten spatial test groups for a paired interval.")
    scores, rows = load_scores(args.runs, plan, weights, patch_group)
    if not rows:
        raise ValueError("No completed 2,000-step runs found.")
    contrasts_out = list(paired_rows(scores, "early" in plan["training"], weights.shape[1]))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "scores.csv", rows)
    write_csv(args.output / "paired_contrasts.csv", contrasts_out)
    print(f"{len(rows)} scores and {len(contrasts_out)} three-seed paired contrasts.")


if __name__ == "__main__":
    main()
