# T5: the sign of q/p in the per-track scale

**Last updated:** 2026-12-07 · **State:** done; both runs plateaued at round 22 (farm clusters 182630, 182631); both criteria met

## The question

Does the rise of the endpoint error above about 35 GeV go away when the per-track scale carries the sign of q/p? T0 to T4 (`../README.md`) put the rise in x and tx, only in the per-track-scale networks, and traced it to `|q/p|` in the scale (`networks/output_forms.py`, `per_track_scale`): the correction is proportional to the signed q/p, so in raw units the network has to give a step of sign at q/p = 0.

Approved by George on 2026-12-01: farm jobs, the per-track straight-line network 64x2 with signed q/p in the scale, self-scaled Broyden, 2 seeds.

## The design

One change against the headline Broyden per-track runs of `do_the_headline_results_hold_on_the_cubic_map` (seeds 1 and 2, runs `4a2ce9cd7133` and `3ab59d0cd0ad`): `network.scale_of_outputs` goes from `per_track` to `per_track_with_the_sign_of_q_over_p`. Every other setting, the track set `5558be31abeb` and the cubic map are the same.

| Configuration | Run | Compared with |
|---|---|---|
| `straight_line_signed_per_track_scale__self_scaled_broyden__seed_1.yaml` | `577624942899` | `4a2ce9cd7133` |
| `straight_line_signed_per_track_scale__self_scaled_broyden__seed_2.yaml` | `bd7684d62753` | `3ab59d0cd0ad` |

The new scale is the old one times sign(q/p), +1 for q/p >= 0, on every component; `per_track` is untouched and the keys of the earlier runs are unchanged (checked on 2026-12-01). Gate: `RK_Pinn_module/tests/test_networks.py::test_the_signed_per_track_scale_is_the_per_track_scale_times_the_sign_of_q_over_p`.

## Criteria (proposed 2026-12-01)

1. The median |dx| at the endpoint per p bin (T0 binning) no longer rises above 35 GeV, in both seeds.
2. The median endpoint error over the whole test split is no worse than that of the unsigned runs.

## Result

Test split, 13,447 tracks, endpoint error in um. Signed runs at round 22 (their last) against the unsigned runs at round 22 (the round of their final test report). Script `analysis/t5_per_bin_at_matched_round.py`; 68% bootstrap bands in `analysis/results/`.

Median |dx|:

| Run | <3 | 3-8 | 8-20 | 20-35 | 35-50 | 50-80 | >80 | all |
|---|---|---|---|---|---|---|---|---|
| seed 1, signed (`577624942899`) | 1.60 | 0.51 | 0.15 | 0.08 | 0.06 | 0.05 | 0.04 | 0.29 |
| seed 1, unsigned (`4a2ce9cd7133`) | 1.60 | 0.60 | 0.30 | 0.21 | 0.24 | 0.88 | 1.83 | 0.45 |
| seed 2, signed (`bd7684d62753`) | 1.41 | 0.49 | 0.19 | 0.11 | 0.08 | 0.05 | 0.03 | 0.31 |
| seed 2, unsigned (`3ab59d0cd0ad`) | 1.82 | 0.69 | 0.33 | 0.37 | 0.34 | 0.50 | 1.36 | 0.53 |

p95 |dx|:

| Run | <3 | 3-8 | 8-20 | 20-35 | 35-50 | 50-80 | >80 | all |
|---|---|---|---|---|---|---|---|---|
| seed 1, signed | 11.0 | 4.62 | 0.96 | 0.38 | 0.35 | 0.25 | 0.19 | 3.89 |
| seed 1, unsigned | 9.79 | 5.08 | 1.43 | 1.07 | 0.73 | 2.04 | 8.16 | 4.44 |
| seed 2, signed | 9.77 | 4.34 | 0.89 | 0.44 | 0.32 | 0.24 | 0.15 | 3.61 |
| seed 2, unsigned | 14.7 | 6.23 | 1.72 | 1.05 | 1.35 | 1.70 | 6.26 | 5.01 |

Median |dy|:

| Run | <3 | 3-8 | 8-20 | 20-35 | 35-50 | 50-80 | >80 | all |
|---|---|---|---|---|---|---|---|---|
| seed 1, signed | 1.36 | 0.55 | 0.26 | 0.15 | 0.10 | 0.08 | 0.06 | 0.37 |
| seed 1, unsigned | 1.78 | 0.68 | 0.32 | 0.26 | 0.23 | 0.16 | 0.23 | 0.49 |
| seed 2, signed | 1.54 | 0.59 | 0.22 | 0.16 | 0.11 | 0.08 | 0.05 | 0.36 |
| seed 2, unsigned | 1.85 | 0.75 | 0.32 | 0.24 | 0.22 | 0.20 | 0.34 | 0.53 |

Median signed dx above 50 GeV (140 positive, 153 negative tracks), positive / negative: seed 1 signed +0.012 / +0.010, unsigned -1.29 / +0.75; seed 2 signed -0.048 / +0.020, unsigned -0.54 / +0.23. The charge-odd bias of the unsigned runs is gone.

1. Criterion 1 is met: in both seeds the median |dx| falls with p in every bin; above 35 GeV it is 0.05 and 0.06 um against 0.43 and 0.41 um.
2. Criterion 2 is met: the whole-split median |dx| is 0.29 against 0.45 um (seed 1) and 0.31 against 0.53 um (seed 2).

Caveats: below 3 GeV, seed 1 is unchanged in the median (1.60 against 1.60) and worse at p95 (11.0 against 9.8 um); seed 2 is better there. At round 20, seed 1 was 1.44 against 1.37 um in this bin. The validation median rises slowly over the rounds in all four runs (signed and unsigned alike).

## Contents

| Name | What it is |
|---|---|
| `configurations/` | the two configurations |
| `analysis/` | `t5_per_bin_at_matched_round.py`: the comparison above, at the signed runs' latest round against the unsigned runs at the same round and at their final test report; `results/t5_per_bin.csv`, `results/t5_signed_dx_by_charge.csv`, `figures/t5_abs_dx_per_bin.png` |
| `farm/` | the farm scripts of `do_the_headline_results_hold_on_the_cubic_map/farm/`, copied; `keeper.sh` differs only in `HERE` and `EXPERIMENT`; `runs.txt` names the two runs, 4 cpus and 16 GB each |

## Smoke check

On 2026-12-01, seed 1 with 2 restarts instead of 25, one round, in a scratch store on the login node (4 threads): see the commit message for the result.
