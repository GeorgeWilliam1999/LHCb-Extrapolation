# GPU bulk timing on the HLT map (8 Dec 2026)

**Field map: `hlt_trilinear_v8r1_up`.** This is the v8r1_up grid with a
trilinear read. LHCb HLT1 (Allen) and HLT2 (Rec) read the field this way.
The reference is RK6 on the same trilinear read. Every table in
`results/l40s_2026-12-08_hlt_map/` has a `field_map` column. Every plot names
the map in its title.

The cubic-map run of 7 Dec is in `results/l40s_2026-12-07_cubic_map/` and
`RESULTS_cubic_map_2026-12-07.md`. Do not mix the numbers of the two runs.

## Run

| Item | Value |
|---|---|
| GPU | NVIDIA L40S (142 SMs, compute 8.9), node wn-pijl-006 |
| Job | HTCondor 207173; 31 min run time, 7 h 50 min in the queue |
| Tracks | 13,447 test start states, float; timed batches 1e3 to 1e6 (copies) |
| Lines | 65: the 48 lines of the cubic run on the trilinear read, plus 17 networks trained on the linear map (label `L` or "lin-trained") |
| Gate | 58 of 65 pass |

## Plots

- `1_accuracy_against_gpu_time.png`: median error against GPU time per track.
  Filled markers: trained on the cubic map. Hollow markers: trained on the
  linear map.
- `5_hlt_against_cubic_map.png`: the same model on the two maps (error and
  time). Numbers in `map_comparison.csv`.
- The stbc copy also has `2_time_against_batch_size.png`. The CPU plot (3) is
  empty: the CPU timing study used the cubic map only.

## Main numbers (N = 1e6, best block)

| Model | Trained on | ns per track | Median (µm) | p95 (µm) |
|---|---|---|---|---|
| Nyström, 12 fixed steps | - | 0.32 | 15.1 | 94.6 |
| Nyström, 19 fixed steps | - | 0.54 | 0.82 | 14.1 |
| RK4, 32 fixed steps | - | 2.13 | 0.30 | 5.53 |
| HLT1 parametrised step | - | 0.89 | 55.6 | 2334 |
| Line + one call, 2x64 | cubic | 0.92 | 26.5 | 245 |
| Line + one call, 2x64 | linear | 0.89 | 28.9 | 359 |
| 12 Nyström steps + one call, 2x64 | cubic | 1.12 | 5.20 | 94.5 |
| 12 Nyström steps + one call, 2x64 | linear | 1.14 | 1.40 | 29.1 |
| 8 Nyström steps + one call, 2x64 | linear | 1.04 | 1.75 | 46.8 |
| LHCb adaptive Nyström, 1 µm (double inside) | - | 40.3 | 4.64 | 38.4 |
| Cash-Karp, 1 µm (double inside) | - | 22.7 | 22.2 | 112 |
| Chain 64x2 | cubic | 1197 | 0.73 | 8.64 |
| Chain 64x2 + one sweep, width 32 | linear | 30.4 | 0.166 | 1.36 |
| Chain 64x2 + one sweep, width 128 | linear | 1275 | 0.166 | 1.35 |
| Path network, alone | cubic | 696 | 524 | 3055 |

## Findings

1. **The trilinear read is 3 to 14 times cheaper for classical methods.**
   RK4 64: 36.8 -> 2.57 ns. Nyström 12: 3.30 -> 0.32 ns. LHCb adaptive
   Nyström 10 µm: 64.6 -> 23.0 ns. The chains change by less than 5 %: their
   cost is the network, not the field read.
2. **On the trilinear map, more work does not give less error below about
   1 µm.** LHCb adaptive Nyström: 4.64 µm at 1 µm tolerance, 5.17 µm at
   0.3 µm, 2.58 µm at 0.1 µm. RK4: 0.30 µm at 32 steps, 1.06 µm at 64 steps.
   On the cubic map the same methods fall smoothly (LHCb 0.1 µm: 0.051 µm;
   RK4 64: 0.077 µm). This matches the earlier step-size finding: the slope
   of the trilinear field jumps at cell faces, and steps that cross a face
   carry the error.
3. **One-call networks trained on the cubic map lose accuracy on the
   trilinear read.** Line + one call 2x64: 4.42 -> 26.5 µm. K=12 + one call:
   1.73 -> 5.20 µm. The linear-trained K=12 network gives 1.40 µm at 1.14 ns.
   A one-call network must be trained on the map it runs on.
4. **Line + one call does not help on the trilinear map.** Both versions
   (cubic- and linear-trained) give 26 to 29 µm, the same as the degree-7
   polynomial (27.5 to 28.1 µm). On this map, 19 fixed Nyström steps give
   0.82 µm in 0.54 ns.
5. **Chains (Network 1) keep their accuracy on the trilinear map.**
   Cubic-trained 64x2: 0.73 µm on both maps. The 128x2 chain is the exception
   (0.31 -> 0.65 µm).
6. **Chain + one sweep, width 32, costs 30 ns for 0.166 µm.** The width-128
   version gives the same error at 1275 ns. The width-32 kernel keeps more in
   registers (95 registers, 512 B local, against 45 registers and 1536 B
   local). The accuracy comes from the sweep: one sweep gives the exact
   2-stage scheme whatever the network gives.
7. **Data transfer** at N = 1e6: 0.93 ms to the device, 0.96 ms to the host
   (about 1.9 ns per track). This is more than the kernel time of every
   one-call method and of every fixed-step method up to RK4 24 steps.

## Gate failures (7 of 65)

| Line | Median GPU / CPU (µm) | Track-by-track p99 (µm) | Cause |
|---|---|---|---|
| line_poly_7, line_poly_9, nystrom_12_poly_9, line_poly_7 (lin-trained) | within 0.1 % | 0.69-2.08 | float summation order in the polynomial (same as on the cubic map) |
| lhcb_step 0.1 µm | 2.584 / 2.581 | 1.52 | not found |
| cash_karp 1 µm | 22.16 / 22.17 | 0.73 | not found |
| cash_karp 0.3 µm | 14.368 / 14.368 | 0.55 | not found |

The three adaptive lines passed on the cubic map (p99 about 0.09 µm). Their
medians agree within 0.5 %. A likely cause: the float start state and the
kinks of the trilinear field change a few adaptive step choices. This is not
verified.

## Caveats

- One seed for each network. Differences under 2x are not claims.
- Every network and the reference work at one fixed plane pair; no Jacobian.
- The full `timing.csv` (780 rows) and the stbc plots are in the run folder on
  stbc (`cuda_bulk_timing_work/gpu_run_hlt_map/`). The md5 sums are in
  `fxg_log_compact.txt`.
- On stbc the plots were made with a local copy of `make_plots.py`. The repo
  version now takes `--main-reader linear` for this run and labels
  linear-trained networks.
