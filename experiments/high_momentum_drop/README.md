# Why does the endpoint error rise at high momentum

**Last updated:** 2026-12-07 · **State:** done. T0 to T4 found the cause; T5 (signed q/p in the scale, 2 farm runs) removes the rise in both seeds

## The question

On the cubic map the per-track straight-line networks get worse above about 35 GeV. These tests look for the cause using only evaluation of the trained runs of `do_the_headline_results_hold_on_the_cubic_map` (branch `cubic_map_standard` at bc936802). Track set `5558be31abeb`, test split of 13,447 tracks, 64 steps x 2 stages, reference RK6 at 0.1 mm.

## Contents

| Script | What it does | Outputs |
|---|---|---|
| `analysis/common.py` | the runs, the p bins, bootstrap, the carry of the test split (cached in `/data/bfys/gscriven/rkpinn_analysis_cache/high_momentum_drop`) | none |
| `analysis/t0_endpoint_errors.py` | signed per-track endpoint errors of 25 runs, the exact GL 64x2 scheme and RK4 64; per-bin median and p95 with 68% bootstrap bands; median dx in quartiles of y, tx, ty, x for p > 20 GeV | `results/t0_*.csv`, `figures/t0_endpoint_error_per_bin.png` |
| `analysis/t1_float32.py` | float64 against a float32 network body and against float32 throughout, two runs | `results/t1_*.csv`, `figures/t1_float32.png` |
| `analysis/t2_stage_corrections.py` | one application from the reference state: network against exact stage corrections, raw output against the raw output needed, stage residuals, in fine signed q/p bins; signed endpoint dx by charge | `results/t2_*.csv`, `figures/t2_stage_corrections.png` |
| `analysis/t3_training_tracks_per_bin.py` | tracks per p bin in each split and in the first round's states | `results/t3_tracks_per_bin.csv`, `figures/t3_tracks_per_bin.png` |
| `analysis/t4_reference_accuracy.py` | RK6 0.1 mm against RK6 0.05 and 0.01 mm and against GL 8x256, on 690 test tracks (100 per bin) | `results/t4_*.csv`, `figures/t4_reference_accuracy.png` |

Run with `PYTHONNOUSERSITE=1 PYTHONPATH=/data/bfys/gscriven/worktrees/cubic_map_standard/RK_Pinn_module/src /data/bfys/gscriven/conda/envs/TE/bin/python analysis/<script>`.

## Findings

1. The rise is in x (and in the slope tx that drives it). It occurs only in the two per-track-scale networks, and in every seed. The global-scale, direct-states and physics-layer networks, the exact scheme and RK4 do not rise.
2. The per-track scale uses |q/p| (`networks/output_forms.py:109`). The correction is proportional to the signed q/p, so in raw units the target is a sign step at q/p = 0 (about +-0.62 in x, +-0.79 in tx). Near q/p = 0 the network's relative stage error grows faster than the scale shrinks.
3. Float32 changes the result by at most about 2% (T1). The reference agrees with RK6 at 0.01 mm to better than 1e-4 um (T4). The training share above 35 GeV is 5% (T3), the same for the global-scale network, which does not rise.

## T5

`t5_signed_scale/`: the per-track Broyden network 64x2 trained again with the sign of q/p in the scale (`scale_of_outputs: per_track_with_the_sign_of_q_over_p`), seeds 1 and 2, runs `577624942899` and `bd7684d62753`. Approved by George on 2026-12-01. Both runs plateaued at round 22. Above 35 GeV the median |dx| is 0.05 and 0.06 um against 0.43 and 0.41 um for the unsigned runs; over the whole test split it is 0.29 and 0.31 um against 0.45 and 0.53 um. Both criteria are met. Tables and caveats in its README.

## Files not committed

The larger per-track CSVs (`t0_per_track_*.csv`, 3 to 18 MB each, and `t1_per_track.csv`, 9 MB) are not in git. Running `t0_endpoint_errors.py` and `t1_float32.py` writes them again from the cache, or from the store if the cache is gone.
