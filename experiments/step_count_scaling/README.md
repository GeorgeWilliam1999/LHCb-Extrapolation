# Step-count scaling

**Last updated:** 2026-12-07

How the test endpoint error of the chained straight-line network (per-track scale, self-scaled Broyden, 2 Gauss-Legendre stages, cubic map) changes with the number of steps N, beside the exact 2-stage scheme (no network) at the same N. Errors are against the RK6 reference on the 13,447 cubic test tracks (`5558be31abeb`).

| Name | What it is |
|---|---|
| `save_per_track_errors.py` | writes `per_track/` and `analysis/summary.csv`; skips a run that has not ended; rerun to add the 4- and 8-step runs |
| `per_track/<N>_<key>.npz` | one network run: radial_um, dx_um, dy_um, dtx, dty, p_gev, q, track_id (row in the test split), event, particle_in_event |
| `per_track/<N>_exact.npz` | the exact scheme at N steps, the same arrays |
| `analysis/summary.csv` | one row per (method, N, seed): median, p68, p95, p99, max radial um and the median per momentum band |

Runs: 4 steps `6463d30ace4c` and 8 steps `7754c23f6937` (submitted 2026-12-07 at commit 5704b4f0, condor 205753 and 205754), 16 `c08a9da58999`, 32 `1978be93a5c3`, 64 seeds 1-5 `4a2ce9cd7133 3ab59d0cd0ad e0d045abcb63 3a96648cde9e 713f38afa7a3`, 128 `29a416b77582`, 256 `df310a272e1a`.
