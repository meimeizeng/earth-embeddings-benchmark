"""Compare input-space pooling operators on the frozen 2021 classification split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from plan_public import SEEDS
from summarize_public import resample_weights, utility, write_csv
from train_public import mean_average_precision, metric, task_stats


ARMS = ("B", "A", "T")
OPERATORS = ("mean", "max", "p90")
STEPS = 12000


def read_features(corpus, patches, classes):
    features = {(arm, op): [] for arm in ARMS for op in OPERATORS}
    targets = []
    for index, patch in enumerate(patches, 1):
        with np.load(corpus / patch) as data:
            valid = data["valid"]
            targets.append(data["landcover_fractions"][classes] >= .1)
            for arm in ARMS:
                pixels = data[arm][:, valid]
                finite = np.isfinite(pixels)
                counts = finite.sum(axis=1)
                sums = np.where(finite, pixels, 0).sum(axis=1, dtype=np.float64)
                means = np.divide(sums, counts, out=np.full(len(counts), np.nan), where=counts > 0)
                maxima = np.max(np.where(finite, pixels, -np.inf), axis=1, initial=-np.inf)
                features[arm, "mean"].append(means)
                features[arm, "max"].append(np.where(counts > 0, maxima, np.nan))
                features[arm, "p90"].append([np.percentile(channel[mask], 90) if count else np.nan for channel, mask, count in zip(pixels, finite, counts)])
        if index % 100 == 0 or index == len(patches):
            print(f"Pooled {index}/{len(patches)} patches", flush=True)
    return {key: np.stack(rows) for key, rows in features.items()}, np.stack(targets)


def standardize(features, n_train):
    from warnings import catch_warnings, simplefilter

    with catch_warnings():
        simplefilter("ignore", RuntimeWarning)
        fill = np.nan_to_num(np.nanmedian(features[:n_train], axis=0))
    features = np.where(np.isfinite(features), features, fill)
    mean, std = features[:n_train].mean(axis=0), features[:n_train].std(axis=0)
    scaled = (features - mean) / np.where(std > 1e-8, std, 1)
    return torch.from_numpy(np.pad(scaled, ((0, 0), (0, 128 - scaled.shape[1]))).astype(np.float32))


def fit(train_x, train_y, test_x, seed, label):
    torch.manual_seed(seed)
    head = nn.Linear(train_x.shape[1], train_y.shape[1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(head(train_x), train_y)
        loss.backward()
        optimizer.step()
        if step % 200 == 0:
            print(json.dumps(dict(configuration=label, seed=seed, step=step,
                                  training_loss=float(loss.detach()))), flush=True)
    with torch.inference_mode():
        return head(test_x).sigmoid().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)

    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    training, test = plan["training"]["S10"], plan["test"]
    patches = training + test
    if (len(training), len(test)) != (2511, 581) or len(set(patches)) != len(patches):
        raise ValueError("Expected nonempty, disjoint, duplicate-free training and test sets.")
    if any("_2021_" not in patch for patch in patches):
        raise ValueError("Expected the same-year 2021 plan.")
    weights, patch_group = resample_weights(plan, 2000)
    n_blocks = weights.shape[1]
    if n_blocks != 30:
        raise ValueError("Need at least ten spatial test groups for a paired interval.")

    classes = plan["class_indices"]
    n_train = len(training)
    features, targets = read_features(Path(plan["corpus"]), patches, classes)
    test_targets = targets[n_train:]
    train_targets = torch.from_numpy(targets[:n_train].astype(np.float32))
    scores, rows = {}, []
    stats_archive = {}
    for (arm, op), values in features.items():
        x = standardize(values, n_train)
        for seed in SEEDS:
            pred = fit(x[:n_train], train_targets, x[n_train:], seed, f"{arm}/{op}")
            stats = np.stack([task_stats("cls", p, y, None) for p, y in zip(pred, test_targets)])
            stats_archive[f"{arm}_{op}_{seed}"] = stats
            blocks = np.zeros((n_blocks, *stats.shape[1:]), dtype=np.float64)
            np.add.at(blocks, patch_group, stats)
            scores[arm, op, seed] = utility("cls", np.tensordot(weights, blocks, axes=1))
            rows.append({"arm": arm, "operator": op, "seed": seed,
                         **metric("cls", stats.sum(axis=0)),
                         "mean_average_precision": mean_average_precision(pred, test_targets)})

    contrasts = []
    for product in ("A", "T"):
        gains = {op: np.stack([scores[product, op, seed] - scores["B", op, seed]
                               for seed in SEEDS]) for op in OPERATORS}
        for label, values in (("mean", gains["mean"]), ("max", gains["max"]),
                              ("p90", gains["p90"]), ("p90_minus_mean", gains["p90"] - gains["mean"]), ("max_minus_mean", gains["max"] - gains["mean"])):
            paired = 100 * values.mean(axis=0)
            low, high = np.percentile(paired[1:], [2.5, 97.5])
            contrasts.append({"product": product, "contrast": label, "gain_pp": paired[0],
                              "ci_low": low, "ci_high": high, "n_blocks": n_blocks,
                              "seed_sd": 100 * values[:, 0].std(ddof=1)})

    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "scores.csv", rows)
    write_csv(args.output / "paired_contrasts.csv", contrasts)
    np.savez_compressed(args.output / "patch_stats.npz", **stats_archive)
    np.savez_compressed(args.output / "mean_features.npz", plan_sha256=hashlib.sha256(plan_bytes).hexdigest(), targets=targets, **{arm: features[arm, "mean"] for arm in ARMS})
    metadata = {"year": 2021, "task": "cls", "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
                "n_train": n_train, "test": test, "n_test": len(test), "n_blocks": n_blocks,
                "class_indices": classes, "seeds": SEEDS, "steps": STEPS}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{len(rows)} fits and {len(contrasts)} paired contrasts saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
