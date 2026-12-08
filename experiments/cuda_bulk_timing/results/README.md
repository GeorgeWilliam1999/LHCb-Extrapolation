# Results: one folder per GPU run

Each folder name ends with the field map that the run used. Every table in a
folder has a `field_map` column, and every plot names the map in its title.

| Folder | Field map | Reference (RK6) | GPU job |
|---|---|---|---|
| `l40s_2026-12-07_cubic_map` | v8r1_up, tricubic B-spline read (project standard) | RK6 on the cubic read | 205740 |
| `l40s_2026-12-08_hlt_map` | `hlt_trilinear_v8r1_up`: v8r1_up, trilinear read, as LHCb HLT1 (Allen) and HLT2 (Rec) read it | RK6 on the trilinear read | 207173 |

The 7 Dec run (cubic) was made before the `field_map` column existed; its
tables hold cubic-map numbers only. The seven `*_trilinear` lines in that run
are timing only.

The 8 Dec run (HLT map) adds 17 networks trained on the linear map (labels end
in `_lintrained_hlt`). Its full `timing.csv` stays on stbc; the folder holds
the scores, the summary, the kernels, the transfers and the comparison with
the cubic run (`map_comparison.csv`). Write-up:
`analysis/RESULTS_hlt_map_2026-12-08.md`.
