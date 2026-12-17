"""Train one matched run from plan_public.py, or smoke-test three tasks on one patch."""

import argparse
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


def training_pixels(files, arm, target_key=None):
    samples = []
    targets = []
    for file in files:
        with np.load(file) as data:
            selected = np.flatnonzero(data["valid"].ravel())[::64]
            values = raw_features(data, arm)
            samples.append(values.reshape(values.shape[0], -1)[:, selected])
            if target_key is not None:
                targets.append(np.nan_to_num(data[target_key].ravel()[selected]))
    return np.concatenate(samples, axis=1), np.concatenate(targets) if targets else None


def fit_scaler(files, arm):
    samples, _ = training_pixels(files, arm)
    # Sample every 64th valid pixel, using training patches alone.
    from warnings import catch_warnings, simplefilter

    with catch_warnings():
        simplefilter("ignore", RuntimeWarning)
        medians = np.nan_to_num(np.nanmedian(samples, axis=1))
        filled = np.where(np.isfinite(samples), samples, medians[:, None])
        means, std = filled.mean(1), filled.std(1)
    return medians, means, np.where(std > 1e-8, std, 1)


class Patches(Dataset):
    def __init__(self, files, arm, task, classes, scaler, representation=None):
        self.files, self.arm, self.task, self.classes = files, arm, task, classes
        self.scaler = [x[:, None, None] for x in scaler] if scaler is not None else None
        self.representation = representation

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with np.load(self.files[index]) as data:
            x = raw_features(data, self.arm)
            valid = data["valid"]
            if self.representation is None:
                median, mean, std = self.scaler
                x = (np.where(np.isfinite(x), x, median) - mean) / std
            else:
                method, transform = self.representation
                x = transform.apply(x.reshape(x.shape[0], -1).T, method).T
                x = x.reshape((x.shape[0], *valid.shape))
            x[:, ~valid] = 0
            x = np.pad(x, ((0, 192 - x.shape[0]), (0, 0), (0, 0)))
            if self.task == "cls":
                target = data["landcover_fractions"][self.classes] >= .1
            else:
                target = np.nan_to_num(data["road" if self.task == "seg" else "building"])
        return x.astype(np.float32), np.asarray(target, np.float32), valid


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
        p = model(x.to(device), valid.to(device)).sigmoid().float().cpu().numpy()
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


def run(args, plan, run_spec, device, representation=None):
    experiment, task, seed, arm, split = run_spec
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    corpus = args.corpus or Path(plan["corpus"])
    classes = plan["temporal_class_indices"] if experiment == "time" else plan["class_indices"]
    training = [corpus / x for x in plan["training"][split]]
    validation = [corpus / x for x in plan["validation"]]
    testing = [corpus / x for x in plan["test"]]
    if not training or not testing:
        raise ValueError("Empty training or test set.")
    scaler = fit_scaler(training, arm) if representation is None else None

    def loader(files, shuffle=False):
        return DataLoader(
            Patches(files, arm, task, classes, scaler, representation), batch_size=args.microbatch, shuffle=shuffle,
            num_workers=args.workers, pin_memory=device.type == "cuda",
            persistent_workers=args.workers > 0, drop_last=shuffle,
        )

    train, val, test = loader(training, True), loader(validation), loader(testing)
    model = Model(task, len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    model.train()
    batches = iter(train)
    best, chosen = -np.inf, None
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    accumulation = args.effective_batch // args.microbatch
    curve_dir = args.output / f"{task}_{arm}_{split}_{seed}"
    curve_dir.mkdir(parents=True, exist_ok=True)
    curve_file = curve_dir / "convergence.jsonl"
    window_loss, window_steps, best_step = 0.0, 0, None
    for step in range(1, args.steps + 1):
        step_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accumulation):
            try:
                x, y, v = next(batches)
            except StopIteration:
                batches = iter(train)
                x, y, v = next(batches)
            x, y, v = x.to(device), y.to(device), v.to(device)
            with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.bfloat16):
                loss = loss_for(task, model(x, v), y, v) / accumulation
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}: {run_spec}")
            step_loss += float(loss.detach())
            loss.backward()
        optimizer.step()
        window_loss += step_loss
        window_steps += 1
        if (step % args.eval_every == 0 or step == args.steps) and validation and experiment != "time":
            val_metrics, *_ = evaluate(model, val, device)
            score = val_metrics[PRIMARY[task]] * (-1 if task == "reg" else 1)
            if score > best:
                best_step = step
                best, chosen = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"{task} {arm} {split} seed={seed} step={step} {val_metrics}", flush=True)
            record = {"step": step, "training_loss_mean": window_loss / window_steps,
                      "best_step": best_step, "validation": val_metrics}
            with curve_file.open("a" if step > args.eval_every else "w") as stream:
                stream.write(json.dumps(record) + "\n")
            window_loss, window_steps = 0.0, 0
            model.train()
    if chosen is not None:
        model.load_state_dict(chosen)
    result, stats, pred, truth = evaluate(model, test, device)
    out = args.output / f"{task}_{arm}_{split}_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        torch.save(model.state_dict(), out / "checkpoint.pt")
    report = {"run": run_spec, "steps": args.steps, "device": str(device), "n_train": len(training),
              "n_validation": len(validation) if experiment != "time" else 0, "n_test": len(testing),
              "patches_per_update": args.effective_batch, "microbatch": args.microbatch,
              "metrics": result, "class_indices": classes, "test": plan["test"], "patch_stats": stats,
              "classification_probabilities": pred, "classification_targets": truth}
    if representation is not None:
        method, transform = representation
        report["representation"] = {"method": method, "rank": transform.rank}
    if hasattr(args, "plan_sha256"):
        report["plan_sha256"] = args.plan_sha256
    staged = out / "metrics.json.tmp"
    staged.write_text(json.dumps(report, indent=2) + "\n")
    staged.replace(out / "metrics.json")
    print(f"{out} {result}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--run-index", type=int, default=0)
    parser.add_argument("--seed", type=int, choices=(11, 23, 37),
                        help="Run the complete matrix for this seed, instead of a single row")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--effective-batch", type=int, default=8)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--smoke", type=Path, help="Use one real pilot patch to check data/model compatibility")
    args = parser.parse_args()
    if args.smoke:
        args.steps, args.effective_batch, args.microbatch = 3, 1, 1
        patch = args.smoke.resolve()
        args.corpus = patch.parent
        plan = {"corpus": str(patch.parent), "class_indices": [0, 1, 2, 3, 4],
                "validation": [], "test": [patch.name], "training": {"pilot": [patch.name]}}
        for task in ("seg", "reg", "cls"):
            for arm in ("B", "A", "T"):
                run(args, plan, ("smoke", task, 11, arm, "pilot"), torch.device(args.device))
        return
    if not args.plan:
        parser.error("Provide --plan or --smoke.")
    if min(args.steps, args.eval_every, args.microbatch, args.effective_batch) < 1 or args.effective_batch % args.microbatch:
        parser.error("Positive step/batch settings required, with effective batch divisible by microbatch.")
    plan = json.loads(args.plan.read_text())
    if args.seed is not None:
        for spec in plan["runs"]:
            if spec[2] == args.seed:
                run(args, plan, spec, torch.device(args.device))
        return
    if not 0 <= args.run_index < len(plan["runs"]):
        parser.error("Run index is outside the frozen matrix.")
    run(args, plan, plan["runs"][args.run_index], torch.device(args.device))


if __name__ == "__main__":
    main()
