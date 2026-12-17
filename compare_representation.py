import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from pooling_short import fit
from plan_public import SEEDS
from summarize_public import resample_weights, utility, write_csv
from train_public import mean_average_precision, task_stats


def representations(values, targets, n, rank):
    medians = np.nan_to_num(np.nanmedian(values[:n], axis=0))
    filled = np.where(np.isfinite(values), values, medians)
    train = filled[:n]
    scale = train.std(axis=0)
    scaled = (filled - train.mean(axis=0)) / np.where(scale > 1e-8, scale, 1)
    z = scaled[:n]
    _, _, basis = np.linalg.svd(z, full_matrices=False)
    if not 0 < rank < min(basis.shape):
        raise ValueError('Invalid target rank')
    projected = scaled @ basis[:rank].T
    centered = targets[:n] - targets[:n].mean(axis=0)
    label_scale = centered.std(axis=0)
    association = (z.T @ centered / n) / np.where(label_scale > 0, label_scale, 1)
    selected = np.argsort(-np.max(np.abs(association), axis=1), kind='stable')[:rank]
    step = np.max(np.abs(projected[:n]), axis=0) / 127
    step = np.where(step > 0, step, 1)
    quantized = np.rint(np.clip(projected / step, -127, 127)).astype(np.int8)
    return {'native': filled, 'native_z': scaled, 'pca': projected,
            'selected': scaled[:, selected], 'pca_int8': quantized.astype(np.float64) * step}


def main():
    plan_path, cache_path, output = map(Path, sys.argv[1:])
    torch.set_num_threads(1)
    raw = plan_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    plan = json.loads(raw)
    train, test = plan['training']['S10'], plan['test']
    if (len(train), len(test)) != (2511, 581) or len(set(train + test)) != 3092:
        raise ValueError('Expected the original buffered split')
    if any('_2021_' not in name for name in train + test):
        raise ValueError('Expected same-year 2021 samples')
    weights, groups = resample_weights(plan, 2000)
    if weights.shape[1] != 30:
        raise ValueError('Expected 30 test blocks')
    with np.load(cache_path) as archive:
        if archive['plan_sha256'].item() != digest:
            raise ValueError('Frozen plan hash differs from pooled feature cache')
        features = {arm: archive[arm] for arm in ('B', 'A', 'T')}
        targets = archive['targets']
    if targets.shape != (3092, len(plan['class_indices'])) or any(len(x)!=3092 for x in features.values()):
        raise ValueError('Incomplete cache')
    n, rank = len(train), 32
    train_targets = torch.from_numpy(targets[:n].astype(np.float32))
    test_targets = targets[n:]
    rows, results = [], {}
    for arm, values in features.items():
        variants = representations(values, targets, n, rank)
        if arm == 'B':
            variants = {'native_z': variants['native_z']}
        for method, channels in variants.items():
            dim = channels.shape[1]
            x = torch.from_numpy(np.pad(channels, ((0, 0), (0, 128-dim))).astype(np.float32))
            runs = []
            for seed in SEEDS:
                pred = fit(x[:n], train_targets, x[n:], seed, f"{arm}/{method}")
                stats = np.stack([task_stats('cls', p, y, None) for p, y in zip(pred, test_targets)])
                block_stats = np.zeros((30, *stats.shape[1:]), dtype=np.float64)
                np.add.at(block_stats, groups, stats)
                f1 = utility('cls', np.tensordot(weights, block_stats, axes=1))
                rows.append(dict(arm=arm, method=method, seed=seed, dimensions=dim, macro_f1=f1[0],
                                 mean_average_precision=mean_average_precision(pred, test_targets)))
                runs.append(f1)
            results[arm, method] = np.stack(runs)
            print(arm, method, results[arm, method][:, 0].mean(), flush=True)
    contrasts = []
    for (arm, method), values in results.items():
        if arm == 'B':
            continue
        refs = [('B', 'native_z')]
        if method != 'native_z':
            refs.append((arm, 'native_z'))
        if method in ('pca_int8', 'selected'):
            refs.append((arm, 'pca'))
        for ref in refs:
            paired = 100 * (values - results[ref])
            delta = paired.mean(axis=0)
            lo, hi = np.quantile(delta[1:], [.025, .975])
            contrasts.append(dict(arm=arm, method=method, reference_arm=ref[0], reference_method=ref[1],
                                  delta_pp=delta[0], low95_pp=lo, high95_pp=hi, seed_sd_pp=paired[:, 0].std(ddof=1)))
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'scores.csv', rows)
    write_csv(output / 'paired_contrasts.csv', contrasts)
    metadata = dict(plan_sha256=digest, train_count=n, test=test, seeds=SEEDS, rank=rank,
                    n_blocks=weights.shape[1], year=2021, pooling='mean')
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
