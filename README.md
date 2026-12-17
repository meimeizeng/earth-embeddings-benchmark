# Earth embeddings benchmark

Code for comparing frozen AlphaEarth and TESSERA inputs with a seasonal Sentinel-2 baseline on built-zone coverage, land-cover classification and road segmentation.

## Verify saved runs

Use Python 3.10+ with NumPy. Copy main.zip, main_180.csv and paper_contrasts.csv from the separate supplementary archive into this folder. Leave main.zip compressed.

    python check_main.py
    python check_map.py

The first command checks 72 paired contrasts using department-stratified spatial block resampling. The second writes audit.csv with mean average precision, paired differences, intervals and run times. B denotes seasonal Sentinel-2, A AlphaEarth, T TESSERA, BA and BT concatenated inputs.

## Experiments

- prepare_public.py is the reference preprocessing implementation. Its identity with the historical preparation run has not been established.
- plan_public.py constructs split plans. Use the archived plan.json for the reported splits.
- train_main_12000_fast_shm.py is the archived main trainer. It requires prepared patches and PyTorch. Run with --help for arguments.
- pooling_short.py, compare_representation.py and run_followup.py cover auxiliary analyses. train_public.py and summarize_public.py provide supporting routines. Check run parameters against the intended experiment before using defaults.

Training requires source products, local data paths and a suitable environment. This repository contains only code and documentation. The supplementary data, run outputs and trained weights are excluded.

## Reproduce the 180 main fits

Use the frozen plan from the supplementary main.zip and a prepared patch directory. The main trainer defaults to 6,000 steps, one seed and three inputs. The commands below explicitly select the paper settings. The auxiliary helper train_public.py has a separate 2,000-step default and is not the main entry point.

Run in Bash with PyTorch and NumPy installed. Set CORPUS to the directory containing the prepared patch files. The default preview only prints the selected runs. To train on CUDA, change preview=(--dry-run) to preview=() and use a fresh output directory.

```bash
set -e
python -m zipfile -e main.zip frozen
preview=(--dry-run)
run_split() {
  local experiment="$1" split="$2"
  shift 2
  python train_main_12000_fast_shm.py \
    --plan frozen/plan.json --corpus "${CORPUS:?Set CORPUS first}" \
    --output runs_12000 --device cuda --steps 12000 --eval-every 200 \
    --effective-batch 8 --microbatch 2 --workers 0 \
    --experiment "$experiment" --split "$split" --tasks reg cls seg \
    --seeds 11 23 37 --cache-dir "cache_12000/$split" --arms "$@" "${preview[@]}"
}
run_split features S10 B A T BA BT
for split in R S0; do run_split space "$split" B A T; done
for pct in 10 25 50; do
  for seed in 11 23 37; do
    run_split labels "S10_${pct}_${seed}" B A T
  done
done
```

Expected counts are 45 feature fits, 54 spatial fits and 81 reduced-label fits. The frozen plan matches each reduced-label split to its seed. Keep split-specific caches separate because validation and test inputs depend on the training scaler. Select checkpoints by validation RMSE, macro-F1 or road IoU, retaining the earliest optimum. The 2,000 bootstrap draws are separate from optimizer updates.
