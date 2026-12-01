# T5: the sign of q/p in the per-track scale

**Last updated:** 2026-12-01 · **State:** prepared; not submitted to the farm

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

## Criteria (proposed, to be agreed with George before the results are read)

1. The median |dx| at the endpoint per p bin (T0 binning) no longer rises above 35 GeV, in both seeds.
2. The median endpoint error over the whole test split is no worse than that of the unsigned runs.

## Contents

| Name | What it is |
|---|---|
| `configurations/` | the two configurations |
| `farm/` | the farm scripts of `do_the_headline_results_hold_on_the_cubic_map/farm/`, copied; `keeper.sh` differs only in `HERE` and `EXPERIMENT`; `runs.txt` names the two runs, 4 cpus and 16 GB each |

## Smoke check

On 2026-12-01, seed 1 with 2 restarts instead of 25, one round, in a scratch store on the login node (4 threads): see the commit message for the result.
