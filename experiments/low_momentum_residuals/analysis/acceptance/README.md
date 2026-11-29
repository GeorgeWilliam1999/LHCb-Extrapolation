# Are the tail tracks pushed out of acceptance? (2026-11-29)

Read only. Path = RK6 reference states on the 257 stored planes of track set 5558be31abeb, test split (13,447 tracks),
from `rkpinn_store/tracks/5558be31abeb/tracks.npz`. Model end states from `../../per_track/*.npz`.

| Command | Output |
|---|---|
| `python acceptance.py` | `tables/acceptance_of_tail_tracks.csv`, `figures/end_positions_and_acceptance.png` |

- Field-map grid (v8r1_up): 81 x 81 x 146 points, 100 mm cells, x and y in [-4000, 4000] mm, z in [-500, 14000] mm.
  Beyond the grid the cubic map clamps its coefficient indices to the edge (no zero field).
- SciFi T1 outer edge at 7826 mm: |x| < 3186 mm, |y| < 2425 mm. Magnet aperture: not in the repository, column left empty.
- Tail = worst 5 % radial end error of each model. Region A = |y at 5 m on the straight line from the start| > 600 mm or |ty0| > 0.2.
- The track set already removes paths that leave the field map (it removed none); every particle has a true SciFi
  state within 60 mm of 7826 mm, because the sample is built from tracker MC hits.
