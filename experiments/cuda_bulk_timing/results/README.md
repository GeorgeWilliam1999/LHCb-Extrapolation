# Results: one folder per GPU run

Each folder name ends with the field map that the run used. Every table in a
folder has a `field_map` column, and every plot names the map in its title.

| Folder | Field map | Reference (RK6) | GPU job |
|---|---|---|---|
| `l40s_2026-12-07_cubic_map` | v8r1_up, tricubic B-spline read (project standard) | RK6 on the cubic read | 205740 |
| `l40s_<date>_hlt_map` | v8r1_up, trilinear read, as LHCb HLT1 (Allen) and HLT2 (Rec) read it | RK6 on the trilinear read | (to come) |

The 7 Dec run (cubic) was made before the `field_map` column existed; its
tables hold cubic-map numbers only. The seven `*_trilinear` lines in that run
are timing only.
