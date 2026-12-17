"""Train one matched run from plan_public.py, or smoke-test three tasks on one patch."""

import argparse
import csv
import os
import shutil
import hashlib
import sys
import time
from datetime import datetime, timezone
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def raw_features(data, arm):
    return np.concatenate([data[name] for name in arm])


def fit_scaler(files, arm):
    samples = []
    for file in files:
        with np.load(file) as data:
            selected = np.flatnonzero(data["valid"].ravel())[::64]
            values = raw_features(data, arm)
            samples.append(values.reshape(values.shape[0], -1)[:, selected])
    samples = np.concatenate(samples, axis=1)
    # Sample every 64th valid pixel, using training patches alone.
    from warnings import catch_warnings, simplefilter

    with catch_warnings():
        simplefilter("ignore", RuntimeWarning)
        medians = np.nan_to_num(np.nanmedian(samples, axis=1))
        filled = np.where(np.isfinite(samples), samples, medians[:, None])
        means, std = filled.mean(1), filled.std(1)
    return medians, means, np.where(std > 1e-8, std, 1)


class Patches(Dataset):
    def __init__(self, files, arm, task, classes, scaler):
        self.files, self.arm, self.task, self.classes = files, arm, task, classes
        self.scaler = [x[:, None, None] for x in scaler]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        median, mean, std = self.scaler
        with np.load(self.files[index]) as data:
            x = raw_features(data, self.arm)
            valid = data["valid"]
            x = (np.where(np.isfinite(x), x, median) - mean) / std
            x[:, ~valid] = 0
            x = np.pad(x, ((0, 192 - x.shape[0]), (0, 0), (0, 0)))
            if self.task == "cls":
                target = data["landcover_fractions"][self.classes] >= .1
            else:
                target = np.nan_to_num(data["road" if self.task == "seg" else "building"])
        return x.astype(np.float32), np.asarray(target, np.float32), valid



class FastCachedPatches(Dataset):
    """Memory-mapped, decompressed, scaled float32 inputs shared across runs.

    Pixels, labels, masks, imputation, and scaling are the same as Patches.
    Inputs retain actual channel count and are zero-padded to 192 on the GPU.
    """
    def __init__(self, cache_path, task, classes):
        self.cache_path = Path(cache_path)
        self.task = task
        self.classes = classes
        self.x = self.valid = self.road = self.building = self.fractions = None
        self._open()

    def _open(self):
        p = self.cache_path
        self.x = np.load(p / 'x.npy', mmap_mode='r')
        self.valid = np.load(p / 'valid.npy', mmap_mode='r')
        if self.task == 'reg':
            self.building = np.load(p / 'building.npy', mmap_mode='r')
        elif self.task == 'seg':
            self.road = np.load(p / 'road.npy', mmap_mode='r')
        elif self.task == 'cls':
            self.fractions = np.load(p / 'fractions.npy', mmap_mode='r')

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index):
        # The arrays are read-only mmaps. Explicit copies avoid PyTorch warnings
        # and keep worker processes from mutating shared cache data.
        x = np.array(self.x[index], dtype=np.float32, copy=True)
        valid = np.array(self.valid[index], dtype=np.bool_, copy=True)
        if self.task == 'cls':
            target = (np.array(self.fractions[index, self.classes], copy=True) >= .1).astype(np.float32)
        elif self.task == 'reg':
            target = np.array(self.building[index], dtype=np.float32, copy=True)
        else:
            target = np.array(self.road[index], dtype=np.float32, copy=True)
        return x, target, valid


def gpu_input(x, device):
    """Move only real channels across PCIe, then reproduce zero-channel padding."""
    x = x.to(device, non_blocking=True)
    n = x.shape[1]
    if n > 192:
        raise ValueError(f'Expected at most 192 channels, got {n}')
    if n < 192:
        x = F.pad(x, (0, 0, 0, 0, 0, 192 - n))
    return x


def dataset_fingerprint(files):
    # Ordered file paths + size + nanosecond mtimes; invalidate cache on changes.
    h = hashlib.sha256()
    for path in files:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f'Corpus patch missing: {p}')
        st = p.stat()
        h.update(f'{p.resolve()}|{st.st_size}|{st.st_mtime_ns}\n'.encode())
    return h.hexdigest()[:20]


def cached_scaler(training, arm, args, logf):
    if args.cache_mode == 'none':
        return fit_scaler(training, arm)
    cache_root = args.cache_dir / 'scalers'
    cache_root.mkdir(parents=True, exist_ok=True)
    key = dataset_fingerprint(training)
    loc = cache_root / f'{arm}_{key}.npz'
    if loc.is_file():
        with np.load(loc) as d:
            return d['medians'], d['means'], d['std']
    print(f'[CACHE] Computing scaler for arm={arm} on {len(training)} patches', flush=True)
    tic = time.perf_counter()
    medians, means, std = fit_scaler(training, arm)
    tmp = cache_root / f'{arm}_{key}.tmp.npz'
    np.savez(tmp, medians=medians, means=means, std=std)
    os.replace(tmp, loc)
    print(f'[CACHE] scaler saved {loc} in {time.perf_counter()-tic:.1f}s', flush=True)
    return medians, means, std


def build_cached_dataset(files, arm, scaler, args, role):
    key = dataset_fingerprint(files)
    loc = args.cache_dir / 'patches' / f'{arm}_{role}_{key}'
    if (loc / 'READY.json').is_file():
        return loc
    if loc.exists():
        # An incomplete cache is never reused. Do not silently repair in place.
        raise RuntimeError(f'Incomplete cache exists: {loc}. Remove only this cache directory after inspection.')

    if not files:
        raise ValueError(f'No files for role={role}')
    with np.load(files[0]) as d:
        x0 = raw_features(d, arm)
        n_channels, h, w = x0.shape
        n_fractions = d['landcover_fractions'].shape[0]
    n = len(files)
    bytes_required = n * h * w * (n_channels * 4 + 1 + 4 + 4) + n * n_fractions * 4
    parent = loc.parent
    parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(parent).free
    if free < bytes_required * 1.02:
        raise RuntimeError(f'Insufficient free disk for float32 cache {loc}: '
                           f'need >= {bytes_required*1.25/2**30:.1f} GiB, '
                           f'free {free/2**30:.1f} GiB. Use --cache-mode none.')
    print(f'[CACHE] Building {role} arm={arm}: {n} patches, '
          f'~{bytes_required/2**30:.2f} GiB, free={free/2**30:.1f} GiB', flush=True)
    tic = time.perf_counter()
    loc.mkdir(parents=False)
    try:
        x_m = np.lib.format.open_memmap(loc / 'x.npy', mode='w+', dtype='float32',
                                        shape=(n, n_channels, h, w))
        v_m = np.lib.format.open_memmap(loc / 'valid.npy', mode='w+', dtype='bool',
                                        shape=(n, h, w))
        r_m = np.lib.format.open_memmap(loc / 'road.npy', mode='w+', dtype='float32',
                                        shape=(n, h, w))
        b_m = np.lib.format.open_memmap(loc / 'building.npy', mode='w+', dtype='float32',
                                        shape=(n, h, w))
        f_m = np.lib.format.open_memmap(loc / 'fractions.npy', mode='w+', dtype='float32',
                                        shape=(n, n_fractions))
        med, mean, std = [v[:, None, None] for v in scaler]
        for i, filename in enumerate(files):
            with np.load(filename) as d:
                x = raw_features(d, arm)
                valid = d['valid']
                # Identical floating-point operation order to original Patches.
                normalized = (np.where(np.isfinite(x), x, med) - mean) / std
                normalized[:, ~valid] = 0
                x_m[i] = normalized.astype(np.float32)
                v_m[i] = valid
                r_m[i] = np.nan_to_num(d['road']).astype(np.float32)
                b_m[i] = np.nan_to_num(d['building']).astype(np.float32)
                f_m[i] = d['landcover_fractions'].astype(np.float32)
            if (i + 1) % 250 == 0 or i + 1 == n:
                print(f'[CACHE] {role} arm={arm}: {i+1}/{n}, '
                      f'{time.perf_counter()-tic:.0f}s', flush=True)
        for obj in (x_m, v_m, r_m, b_m, f_m):
            obj.flush()
        del x_m, v_m, r_m, b_m, f_m
        (loc / 'READY.json').write_text(json.dumps({
            'arm': arm, 'role': role, 'files': n, 'fingerprint': key,
            'channels': n_channels, 'dtype': 'float32',
            'first_file': str(files[0]),
        }, indent=2))
        print(f'[CACHE] READY {loc} ({time.perf_counter()-tic:.1f}s)', flush=True)
        return loc
    except BaseException:
        print(f'[CACHE] FAILED, incomplete directory retained for inspection: {loc}',flush=True)
        raise

def conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.GroupNorm(8, out_channels), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.GroupNorm(8, out_channels), nn.ReLU(),
    )


class Model(nn.Module):
    def __init__(self, task, nclasses):
        super().__init__()
        self.task = task
        self.enc = nn.ModuleList((conv(192, 32), conv(32, 64), conv(64, 128)))
        if task == "cls":
            self.head = nn.Linear(128, nclasses)
        else:
            self.dec = nn.ModuleList((conv(192, 64), conv(96, 32)))
            self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x, valid):
        hi = self.enc[0](x)
        mid = self.enc[1](F.max_pool2d(hi, 2))
        low = self.enc[2](F.max_pool2d(mid, 2))
        if self.task == "cls":
            weight = F.avg_pool2d(valid[:, None].float(), 4)
            return self.head((low * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(1))
        for skip, layer in zip((mid, hi), self.dec):
            low = F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            low = layer(torch.cat((low, skip), dim=1))
        return self.head(low)[:, 0]


def loss_for(task, logits, target, valid):
    if task == "cls":
        return F.binary_cross_entropy_with_logits(logits, target)
    logits, target = logits[valid], target[valid]
    pred = logits.sigmoid()
    if task == "reg":
        return F.huber_loss(pred, target, delta=.1)
    dice_loss = 1 - (2 * (pred * target).sum() + 1) / (pred.sum() + target.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss


def confusion(pred, target):
    return np.array([(pred & target).sum(axis=0), (pred & ~target).sum(axis=0),
                     (~pred & target).sum(axis=0)])


def task_stats(task, prediction, target, valid):
    if task == "cls":
        pred, target = prediction >= .5, target >= .5
        return np.stack((pred & target, pred & ~target, ~pred & target)).astype(np.int64)
    if task == "seg":
        return confusion(prediction[valid] >= .5, target[valid] >= .5)
    delta = prediction[valid] - target[valid]
    built = target[valid] > 0
    return np.array([(delta**2).sum(dtype=np.float64), len(delta),
                     np.abs(delta).sum(dtype=np.float64), (delta[built]**2).sum(dtype=np.float64), built.sum()])


def metric(task, stats):
    if task == "reg":
        sse, count, absolute, pos_sse, pos_n = stats
        return {"rmse": float(np.sqrt(sse / count)), "mae": float(absolute / count),
                "positive_rmse": float(np.sqrt(pos_sse / pos_n)) if pos_n else None}
    tp, fp, fn = stats
    f1 = (2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean().item()
    if task == "cls":
        return {"macro_f1": f1}
    return {"road_iou": float(tp / max(tp + fp + fn, 1)), "dice": f1}


PRIMARY = {"seg": "road_iou", "reg": "rmse", "cls": "macro_f1"}


@torch.inference_mode()
def evaluate(model, data, device):
    model.eval()
    stats, pred, truth = [], [], []
    for x, target, valid in data:
        p = model(gpu_input(x, device), valid.to(device, non_blocking=True)).sigmoid().float().cpu().numpy()
        for pp, tt, vv in zip(p, target.numpy(), valid.numpy()):
            stats.append(task_stats(model.task, pp, tt, vv))
            if model.task == "cls":
                pred.append(pp.tolist())
                truth.append(tt.tolist())
    scores = metric(model.task, np.sum(stats, axis=0))
    if model.task == "cls":
        scores["mean_average_precision"] = mean_average_precision(np.asarray(pred), np.asarray(truth))
    return scores, [s.tolist() for s in stats], pred, truth


def mean_average_precision(probabilities, targets):
    average_precisions = []
    for p, y in zip(probabilities.T, targets.T):
        if y.sum() == 0:
            average_precisions.append(0)
            continue
        order = np.argsort(-p, kind="stable")
        thresholds = np.flatnonzero(np.r_[p[order][1:] != p[order][:-1], True])
        tp = y[order].cumsum()[thresholds]
        precision = tp / (thresholds + 1)
        average_precisions.append(float((np.diff(tp, prepend=0) * precision).sum() / y.sum()))
    return float(np.mean(average_precisions))


def run(args, plan, run_spec, device, plan_hash):
    """Exact original model/optimizer/evaluation; extended steps and persistent validation logs."""
    experiment, task, seed, arm, split = run_spec
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    corpus = args.corpus or Path(plan["corpus"])
    classes = plan["temporal_class_indices"] if experiment == "time" else plan["class_indices"]
    training = [corpus / x for x in plan["training"][split]]
    validation = [corpus / x for x in plan["validation"]]
    testing = [corpus / x for x in plan["test"]]
    if not training or not validation:
        raise ValueError("Both training and validation must be nonempty.")
    if not args.no_test and not testing:
        raise ValueError("Test set is empty.")
    out = args.output / f"{task}_{arm}_{split}_{seed}"
    complete = out / "complete.json"
    if complete.exists() and not args.overwrite:
        print(f"[SKIP] Completed: {out}", flush=True)
        return
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"{out} exists (may be incomplete). Use --overwrite after inspection.")
    out.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        complete.unlink(missing_ok=True)

    def emit(message, log_handle):
        message = str(message)
        print(message, flush=True)
        log_handle.write(message + "\n")
        log_handle.flush()

    with (out / "train.log").open("w", encoding="utf-8", buffering=1) as logf, \
         (out / "validation.csv").open("w", newline="", encoding="utf-8", buffering=1) as valf, \
         (out / "training_loss.csv").open("w", newline="", encoding="utf-8", buffering=1) as lossf:

        val_columns = [
            "experiment", "task", "seed", "arm", "split", "step", "primary_metric",
            "primary_value", "is_new_best", "best_step", "best_primary_value",
            "road_iou", "dice", "rmse", "mae", "positive_rmse", "macro_f1",
            "mean_average_precision",
        ]
        val_writer = csv.DictWriter(valf, fieldnames=val_columns)
        val_writer.writeheader()
        loss_writer = csv.DictWriter(lossf, fieldnames=["step", "loss"])
        loss_writer.writeheader()
        emit(f"[START] spec={run_spec} steps={args.steps} eval_every={args.eval_every} "
             f"plan_sha256={plan_hash} output={out} device={device}" 
             f"cuda_name={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}", logf)

        prep_begin = time.perf_counter()
        scaler = cached_scaler(training, arm, args, logf)
        if args.cache_mode == 'disk':
            cache_dirs = {
                'train': build_cached_dataset(training, arm, scaler, args, 'train'),
                'val': build_cached_dataset(validation, arm, scaler, args, 'val'),
            }
            if not args.no_test:
                cache_dirs['test'] = build_cached_dataset(testing, arm, scaler, args, 'test')
        else:
            cache_dirs = None

        def loader(files, shuffle=False):
            if cache_dirs is not None:
                role = 'train' if shuffle else ('val' if files is validation else 'test')
                dataset = FastCachedPatches(cache_dirs[role], task, classes)
            else:
                dataset = Patches(files, arm, task, classes, scaler)
            return DataLoader(
                dataset, batch_size=args.microbatch,
                shuffle=shuffle, num_workers=args.workers,
                pin_memory=device.type == "cuda",
                persistent_workers=args.workers > 0, drop_last=shuffle,
            )

        emit(f"[TIMING] preprocessing_seconds={time.perf_counter()-prep_begin:.1f}", logf)
        train, val = loader(training, True), loader(validation)
        model = Model(task, len(classes)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        model.train()
        batches = iter(train)
        best, chosen, best_step, best_metrics = -np.inf, None, None, None
        amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
        accumulation = args.effective_batch // args.microbatch
        started = time.time()

        # Re-run from step 1: original checkpoints contain only model weights, not
        # optimizer, shuffled-loader state, or RNG state. Do not 'resume' from them.
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accumulation):
                try:
                    x, y, v = next(batches)
                except StopIteration:
                    batches = iter(train)
                    x, y, v = next(batches)
                x, y, v = gpu_input(x, device), y.to(device, non_blocking=True), v.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.bfloat16):
                    loss = loss_for(task, model(x, v), y, v) / accumulation
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}: {run_spec}")
                step_loss = step_loss + loss.detach()
                loss.backward()
            optimizer.step()

            # Log training loss only at evaluation intervals; it is not a validation metric.
            if step % args.eval_every == 0 or step == args.steps:
                loss_writer.writerow({"step": step, "loss": float(step_loss.detach().cpu())})
                eval_begin = time.perf_counter()
                val_metrics, *_ = evaluate(model, val, device)
                val_seconds = time.perf_counter() - eval_begin
                value = float(val_metrics[PRIMARY[task]])
                score = value * (-1 if task == "reg" else 1)
                is_new_best = score > best
                if is_new_best:
                    best = score
                    best_step = step
                    best_metrics = dict(val_metrics)
                    chosen = {k: tensor.detach().cpu().clone()
                              for k, tensor in model.state_dict().items()}
                row = {
                    "experiment": experiment, "task": task, "seed": seed,
                    "arm": arm, "split": split, "step": step,
                    "primary_metric": PRIMARY[task], "primary_value": value,
                    "is_new_best": int(is_new_best), "best_step": best_step,
                    "best_primary_value": best_metrics[PRIMARY[task]],
                }
                row.update(val_metrics)
                val_writer.writerow(row)
                emit(f"[VALIDATION] {task} {arm} {split} seed={seed} "
                     f"step={step} {val_metrics} best_step={best_step} "
                     f"validation_seconds={val_seconds:.1f}", logf)
                model.train()

                if args.save_milestones and (step == 2000 or step == 4000 or step == args.steps):
                    torch.save(model.state_dict(), out / f"checkpoint_step_{step}.pt")

        if chosen is None:
            raise RuntimeError("No validation checkpoint selected.")
        model.load_state_dict(chosen)
        torch.save(model.state_dict(), out / "checkpoint.pt")

        # Test is never consulted for selecting the checkpoint.
        result, stats, pred, truth = (None, [], [], [])
        if not args.no_test:
            test = loader(testing)
            result, stats, pred, truth = evaluate(model, test, device)

        report = {
            "run": run_spec, "steps": args.steps, "eval_every": args.eval_every,
            "device": str(device), "plan_sha256": plan_hash,
            "n_train": len(training), "n_validation": len(validation),
            "n_test": len(testing), "patches_per_update": args.effective_batch,
            "microbatch": args.microbatch, "lr": 3e-4, "weight_decay": 1e-4,
            "best_step": best_step, "best_validation_metrics": best_metrics,
            "metrics": result, "class_indices": classes, "test": plan["test"],
            "patch_stats": stats,
            "classification_probabilities": pred, "classification_targets": truth,
            "elapsed_seconds": round(time.time() - started, 2),
        }
        (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n",
                                          encoding="utf-8")
        complete.write_text(json.dumps({
            "run": run_spec, "best_step": best_step, "best_validation_metrics": best_metrics,
            "finished_utc": datetime.now(timezone.utc).isoformat()
        }, indent=2) + "\n", encoding="utf-8")
        emit(f"[DONE] {out} best_step={best_step} best_validation={best_metrics} "
             f"test={result}", logf)


def main():
    parser = argparse.ArgumentParser(
        description="Rerun frozen IGN primary benchmark with extended validation logging."
    )
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--corpus", type=Path,
                        help="Override plan['corpus'] only if the corpus was relocated.")
    parser.add_argument("--output", type=Path, default=Path("extended_validation_runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--effective-batch", type=int, default=8)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0,
                        help="Try zero with mmap cache first; extra workers may increase I/O.")
    parser.add_argument("--cache-mode", choices=("disk", "none"), default="disk",
                        help="disk: cached float32, decompressed inputs; none: original NPZ loader.")
    parser.add_argument("--cache-dir", type=Path, default=Path("fast_dataset_cache"),
                        help="Persistent cache directory; prefer a fast local SSD with free space.")
    parser.add_argument("--experiment", default="features")
    parser.add_argument("--split", default="S10")
    parser.add_argument("--tasks", nargs="+", choices=("seg", "reg", "cls"),
                        default=["seg", "reg", "cls"])
    parser.add_argument("--arms", nargs="+", choices=("B", "A", "T", "BA", "BT"),
                        default=["B", "A", "T"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=(11, 23, 37),
                        default=[11], help="Default is one-seed pilot.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print matching frozen run specs without training.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace results for an existing run. Use cautiously.")
    parser.add_argument("--no-test", action="store_true",
                        help="Skip final held-out test evaluation.")
    parser.add_argument("--save-milestones", action="store_true",
                        help="Save current models at steps 2000, 4000 and final.")
    args = parser.parse_args()

    if min(args.steps, args.eval_every, args.microbatch, args.effective_batch) < 1 \
            or args.effective_batch % args.microbatch:
        parser.error("Positive step/batch settings required; effective batch divisible by microbatch.")
    if not args.plan.is_file():
        parser.error(f"Plan not found: {args.plan}")
    raw = args.plan.read_bytes()
    plan_hash = hashlib.sha256(raw).hexdigest()
    plan = json.loads(raw)
    selected = [spec for spec in plan["runs"]
                if spec[0] == args.experiment and spec[1] in args.tasks
                and spec[2] in args.seeds and spec[3] in args.arms
                and spec[4] == args.split]
    if not selected:
        parser.error("No matching runs in frozen plan.json; use --dry-run and inspect plan['runs'].")
    print(f"plan_sha256={plan_hash} selected={len(selected)}", flush=True)
    for spec in selected:
        print(f"  {spec}", flush=True)
    if args.dry_run:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but no GPU is available.")
    args.output.mkdir(parents=True, exist_ok=True)
    # Fail fast for existing incomplete runs, before spending GPU time.
    for _, task, seed, arm, split in selected:
        d = args.output / f"{task}_{arm}_{split}_{seed}"
        if d.exists() and not (d / "complete.json").exists() and not args.overwrite:
            parser.error(f"Incomplete output dir exists: {d}; move it to a backup before restarting.")
    for idx, spec in enumerate(selected, start=1):
        print(f"\n=== RUN {idx}/{len(selected)} {spec} ===", flush=True)
        run(args, plan, spec, torch.device(args.device), plan_hash)


if __name__ == "__main__":
    main()
