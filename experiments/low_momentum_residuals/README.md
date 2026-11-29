# Low-momentum residuals (2026-11-29)

Full endpoint residual distributions of 13 models on the TEST split of track set 5558be31abeb (13,447 tracks),
cubic map, 2648.2 -> 7826 mm, against the RK6 end state on the cubic map. Read-only analysis on stbc-i2,
no farm jobs. The runs, exports and compiled harness of `../accuracy_vs_speed` were only read.

| Step | Command (from analysis/) | Output |
|---|---|---|
| per-track end states | `python dump_per_track.py [short_name ...]` | `../per_track/<short_name>.npz`, `../scratch/start_state_cubic_at_2665.f64` |
| distributions | `python residual_distributions.py ../per_track ./out` | `out/tables/*.csv`, `out/figures/*.png` |

- Compiled models are rerun with `accuracy_vs_speed/build/stbc-i3/fx run` (same methods, precisions and exports as
  `accuracy_vs_speed/scripts/points.py`); every test median matches `accuracy_vs_speed/analysis/scores_i3.csv`.
- Network 4 alone reuses the stored Python end states `accuracy_vs_speed/scratch/family4_python_end_states_sweeps0.f64`.
- HLT1 step: start carried to 2665 mm by RK4 64 steps on the cubic map (double), as in accuracy_vs_speed; the file
  stores the 2648.2 mm start so that all files share one start array.
- `residual_distributions.py` was supplied by the cloud thread; its signed rows in `quantiles_by_momentum.csv` hold
  the 1, 16, 50, 84, 99 % points in the columns q50..q99.
