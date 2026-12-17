"""Freeze matched spatial and temporal splits from accepted public-corpus patches."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


REGIONS = ("D034", "D011")
SEEDS = (11, 23, 37)


def order_key(seed, value):
    return hashlib.sha256(f"{seed}:{value}".encode()).digest()


def block_of(west, north):
    block = west // 10000, (north - 1) // 10000
    if (west + 1279) // 10000 != block[0] or (north - 1280) // 10000 != block[1]:
        raise ValueError("A 1,280 m patch crosses a block boundary.")
    return block


def near_patch(west, north, block):
    x, y = (part * 10000 for part in block)
    dx = max(x - west - 1280, west - x - 10000, 0)
    dy = max(y - north, north - 1280 - y - 10000, 0)
    return dx * dx + dy * dy < 10000**2


def near_block(block, other):
    dx, dy = (max(abs(a - b) - 1, 0) for a, b in zip(block, other))
    return dx * dx + dy * dy < 1


def load_patches(corpus):
    records = {}
    for file in sorted(corpus.glob("*.json")):
        row = json.loads(file.read_text())
        if not row.get("eligible") or row.get("pilot"):
            continue
        if not (corpus / row["patch_file"]).is_file():
            raise ValueError(f"Missing patch for {file.name}")
        point = row["west"], row["north"]
        key = row["year"], point
        if key in records:
            # Border patches can be eligible in both releases only if the references overlap.
            raise ValueError(f"Repeated eligible footprint {key}; verify the region boundary.")
        row["block"] = block_of(*point)
        records[key] = row
    return records


def spatial_partitions(rows):
    by_region = {region: defaultdict(list) for region in REGIONS}
    for row in rows:
        by_region[row["department"]][row["block"]].append(row)
    candidates = {r: [b for b, p in groups.items() if len(p) >= 8] for r, groups in by_region.items()}
    for r, blocks in candidates.items():
        if len(blocks) < 20:
            raise ValueError(f"{r}: need at least 20 blocks with eight accepted patches; have {len(blocks)}.")
    for attempt in range(100):
        heldout = set()
        test = []
        for r, blocks in candidates.items():
            available = [b for b in blocks if b not in heldout]
            anchor = min(available, key=lambda b: order_key(attempt, (r, b)))
            chosen = sorted(available, key=lambda b: (math.dist(b, anchor), b))[:max(10, math.ceil(len(blocks) / 5))]
            heldout.update(chosen)
            for b in chosen:
                ranked = sorted(by_region[r][b], key=lambda p: order_key(11, p["patch_file"]))
                test.extend(ranked[:len(ranked) // 2])
        val_blocks = set()
        for r, blocks in candidates.items():
            available = [b for b in blocks if not any(near_block(b, t) for t in heldout | val_blocks)]
            if len(available) < 3:
                break
            anchor = min(available, key=lambda b: order_key(attempt, (r, "val", b)))
            val_blocks.update(sorted(available, key=lambda b: (math.dist(b, anchor), b))[:3])
        if len(val_blocks) < 6:
            continue
        test_ids = {r["patch_file"] for r in test}
        validation = [r for r in rows if r["block"] in val_blocks]
        training = {split: [] for split in ("R", "S0", "S10")}
        for region in REGIONS:
            common = [r for r in rows if r["department"] == region and r["patch_file"] not in test_ids
                      and not any(near_patch(r["west"], r["north"], b) for b in val_blocks)]
            common.sort(key=lambda r: order_key(11, r["patch_file"]))
            blocked = [r for r in common if r["block"] not in heldout]
            buffered = [r for r in blocked if not any(near_patch(r["west"], r["north"], b) for b in heldout)]
            n = min(len(buffered), 2048)
            if n < 100:
                break
            for split, eligible in zip(training, (common, blocked, buffered)):
                training[split].extend(eligible[:n])
        if all(sum(p["department"] == r for p in training["S10"]) >= 100 for r in REGIONS):
            return training, validation, test
    raise ValueError("Could not select disjoint test/validation blocks with enough buffered training patches.")


def build_plan(records):
    rows = [r for (year, _), r in records.items() if year == 2021]
    training, validation, test = spatial_partitions(rows)
    names = lambda rr: [r["patch_file"] for r in rr]
    support = [sum(p["landcover_fractions"][i] >= .1 for p in training["S10"]) for i in range(5)]
    indices = [i for i, n in enumerate(support) if n >= 20]
    if len(indices) < 2:
        raise ValueError(f"Insufficient training support for multi-label classification: {support}")
    plan = {"class_indices": indices, "class_support": support, "validation": names(validation), "test": names(test),
            "test_blocks": {p["patch_file"]: list(p["block"]) for p in test},
            "test_regions": {p["patch_file"]: p["department"] for p in test},
            "training": {name: names(pool) for name, pool in training.items()}}
    for seed in SEEDS:
        for budget in (10, 25, 50):
            picked = []
            for region in REGIONS:
                rr = [r for r in training["S10"] if r["department"] == region]
                rr.sort(key=lambda r: order_key(seed, r["patch_file"]))
                picked.extend(rr[:math.ceil(len(rr) * budget / 100)])
            plan["training"][f"S10_{budget}_{seed}"] = names(picked)

    earlier, same = [], []
    for late in training["S10"]:
        early = records.get((2018, (late["west"], late["north"])))
        if early and early["department"] == late["department"]:
            earlier.append(early)
            same.append(late)
    if all(sum(r["department"] == region for r in earlier) >= 100 for region in REGIONS):
        common_classes = [i for i in indices if all(sum(p["landcover_fractions"][i] >= .1 for p in arm) >= 20
                                                    for arm in (earlier, same))]
        if len(common_classes) >= 2:
            plan["training"].update(early=names(earlier), same_year=names(same))
            plan["temporal_class_indices"] = common_classes
    return plan


def run_matrix(plan):
    for task in ("seg", "reg", "cls"):
        for seed in SEEDS:
            for arm in ("B", "A", "T", "BA", "BT"):
                yield ("features", task, seed, arm, "S10")
            for arm in ("B", "A", "T"):
                for budget in (10, 25, 50):
                    yield ("labels", task, seed, arm, f"S10_{budget}_{seed}")
                for split in ("R", "S0"):
                    yield ("space", task, seed, arm, split)
                if "early" in plan["training"]:
                    for split in ("early", "same_year"):
                        yield ("time", task, seed, arm, split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--output", type=Path, default=Path("plan.json"))
    args = parser.parse_args()
    plan = build_plan(load_patches(args.corpus))
    plan["corpus"] = str(args.corpus.resolve())
    plan["runs"] = list(run_matrix(plan))
    args.output.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"{len(plan['runs'])} runs, {len(plan['test'])} test patches: {args.output}")


if __name__ == "__main__":
    main()
