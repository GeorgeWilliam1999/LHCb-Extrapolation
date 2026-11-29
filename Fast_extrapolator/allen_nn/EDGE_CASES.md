# The edge cases of the magnet crossing, and why training does not fix them

2026-11-29. All diagnosis is on the 13,684 VALIDATION tracks of track set `afc61a558211` (linear map v8r1 up,
planes z0 = 2648.2 mm to z1 = 7826 mm). The training set is read only where it is the object (density, loss).
No ARKN fallback anywhere. One seed per network: differences under 2× are not claimed.

## Symbols

| symbol | meaning |
|---|---|
| s0 = (x0, y0, tx0, ty0, q/p) | the track state on z0 = 2648.2 mm (x, y in mm; tx, ty the slopes; q/p times c in the units of the tool) |
| y5, x5 | y and x of the straight line from s0 at z = 5000 mm: y5 = y0 + ty0 (5000 − z0); a label of where the track goes, not a fit |
| s12 | the end state of 12 equal Nyström steps from z0 to z1 (3 field reads a step, 36 in all) |
| reference | the end state of RK4 with 4,000 steps in double on the same map (equal to the track-set reference to 0.001 µm median) |
| target | reference − s12: what the network must add |
| u | the target in the network's own units: target / (σ_out · (q/p) / σ_qp); σ_out = (9.4 µm, 1.3 µm, 6.9 µrad, 1.3 µrad) for (x, y, tx, ty) |
| tool | s12 + the network (K = 12, 2 hidden layers of 64), no fallback |
| error | radial end-point error, √(Δx² + Δy²), in µm |
| corner | y5 > 700 mm (upper) or y5 < −700 mm (lower) |

## 1. Where the edge cases are

![paths over |B|](figures/edge_cases/a1_paths_zy_absB.png)

**Figure a1.** |B| in the (z, y) plane at x = 32 mm. The green lines are the 50 worst validation tracks. The blue
lines are 40 core tracks. The white lines are the 12 step planes. The dashed box is the upper pole region.
The worst tracks all head up and run into the edge of the high-field region near the upper pole, at z ≈ 3.8–4.9 m.

![paths over dBy/dz](figures/edge_cases/a2_paths_zy_dBydz.png)

**Figure a2.** dBy/dz in the same plane. Near the pole the field changes sign and size within 100–200 mm.

![paths in z-x](figures/edge_cases/a3_paths_zx_absB.png)

**Figure a3.** The same 50 tracks in (z, x), over |B| at y = 1100 mm. They spread over x = −2.5 … +1 m.

![error over x, y](figures/edge_cases/b_error_xy.png)

**Figure b.** Every validation track at z = 5 m (left) and at the end plane (right), coloured by the tool's error.
The red box is the upper corner, the orange box the lower corner. The large errors sit in the upper box.

![training vs failing density](figures/edge_cases/d_density_training_vs_failing.png)

**Figure d.** Left: the training tracks at z = 5 m. Right: the validation tracks that fail (error > 200 µm).
The failures sit where training tracks are rare, but not absent (table 3).

### Clusters of the worst 1 % (137 tracks, error ≥ 636 µm)

Table 1. Each cluster is a region of y5 and p. "med / 99 %" are over the whole region, in µm.

| cluster | tracks in region | of the worst 1 % | tool | 12 steps | 48 steps | corner network | ARKN | p of its worst tracks (GeV, min / median / max) |
|---|---|---|---|---|---|---|---|---|
| upper corner, y5 > 700 | 429 (3.1 %) | 134 (98 %) | 195 / 14,574 | 377 / 16,123 | 46 / 670 | 104 / 5,543 | 39 / 208 | 2.2 / 3.4 / 18.8 |
| lower corner, y5 < −700 | 430 (3.1 %) | 3 (2 %) | 29 / 552 | 114 / 2,291 | 49 / 374 | 27 / 536 | 25 / 141 | 2.8 / 3.2 / 4.2 |
| p < 3 GeV, \|y5\| ≤ 700 | 1,402 (10.2 %) | 0 | 6.7 / 56 | 51 / 143 | 4.1 / 34 | 6.7 / 56 | 15 / 66 | – |
| all other tracks | 11,423 (83.5 %) | 0 | 1.0 / 20 | 12 / 69 | 0.5 / 17 | 1.0 / 20 | 8.8 / 44 | – |

![upper corner](figures/edge_cases/c1_cluster_upper_corner.png)
![lower corner](figures/edge_cases/c2_cluster_lower_corner.png)
![low p](figures/edge_cases/c3_cluster_low_p_lt_3_GeV.png)
![other](figures/edge_cases/c4_cluster_other.png)

**Figures c1–c4.** Left: where the cluster is (grey: all tracks; blue: the cluster; red: its tracks in the worst 1 %).
Right: the error of the tool, of 12 plain steps, of the tool with the 48-step rule, and of the ARKN.

What the clusters say:

- There is **one** edge case: the upper corner. It holds 134 of the 137 worst tracks.
- The lower corner is milder. Its tool error at 99 % is 552 µm, against 14.6 mm in the upper corner.
- Low momentum alone is not an edge case. Below 3 GeV and outside the corner, the tool's 99 % is 56 µm.
- The two hot cells of the earlier 99 % map (x0 ≈ −300 mm, tx0 ≈ −0.12; x0 ≈ 0, tx0 ≈ +0.05) are the upper corner seen in
  another projection. All their tracks above 200 µm have |y5| > 700 mm; the rest of each cell stays below 57 µm.
- No track leaves the field grid: the worst 50 paths stay within |x| ≤ 2.5 m and |y| ≤ 2.0 m; the grid spans ±4 m.
- One validation track is outside the training box. It is not among the worst.
- Charge does not matter: 80 positive and 57 negative tracks in the worst 1 %.
- The error comes from the fixed steps, not the network. In the upper corner the 12 plain steps are already wrong by
  377 µm (median) and 16 mm (99 %). The network removes only part of that.

### Why the upper side and not the lower side

![field up vs down](figures/edge_cases/a4_field_up_vs_down.png)

**Figure a4.** |B| against |y| at the x of the worst tracks (x = −330 mm), at three z. Red: up. Blue: down, mirrored.
The field strength is about the same on both sides (within ±0.15 T at |y| = 1.0–1.2 m).

![roughness](figures/edge_cases/a5_roughness_up_vs_down.png)

**Figure a5.** For every corner track with |y5| > 800 mm: the total variation of dBy/dz along its true path (the sum of
all the jumps of the slope of By) against the error of 12 plain steps.

Table 2. The field along the true paths, |y5| > 800 mm.

| side | tracks | tool > 200 µm | 12 steps, median error | largest \|B\| on the path | largest \|dBy/dz\| | total variation of dBy/dz | p, median |
|---|---|---|---|---|---|---|---|
| up | 274 | 202 | 1,215 µm | 1.30 T | 1.24 T/m | 8.9 T/m | 3.8 GeV |
| down | 281 | 24 | 145 µm | 1.27 T | 1.09 T/m | 4.1 T/m | 4.2 GeV |

- The size of the field is the same on both sides.
- The field on the upper paths is twice as rough: the total variation of dBy/dz is 8.9 against 4.1 T/m.
- The error of the fixed steps follows the roughness: the correlation of the two (in log) is 0.81 over all 555 tracks.
- So the asymmetry is in the map itself, in its fine structure near the upper pole. The tracks are symmetric.

### The two worst tracks, step by step

![worst 1](figures/edge_cases/e1_worst_track_steps_and_field.png)
![worst 2](figures/edge_cases/e2_worst_track_steps_and_field.png)

**Figures e1, e2.** Left: the local error of each of the 12 steps (one step started on the reference state). Right: By
and Bz along the true path, sampled every 2.6 mm, and By at the 3 reads of every step.

- Track 11207: p = 3.4 GeV, y0 = 627 mm, ty0 = 0.235. Tool 27.3 mm, 12 steps 27.1 mm, 48 steps 0.35 mm, ARKN 0.16 mm.
- Track 10038: p = 3.4 GeV, y0 = 632 mm, ty0 = 0.239. Tool 26.1 mm, 12 steps 25.9 mm, 48 steps 0.65 mm, ARKN 0.17 mm.
- Steps 4 to 10 (z = 3.9–6.5 m) each make 0.1–1 mm of local error. The step-error estimate sees none of this as large.
- The 36 reads follow By well. What they miss is the structure between them. Bz falls from +0.7 to −0.2 T within
  about 100 mm at z ≈ 3.95 m, and By has wiggles of 100 mm length. A 430 mm step cannot integrate that.

## 2. Why training on the edge cases does not work

### 2a. The target has kinks, and they come from the 12 steps, not from the physics

![scan y0](figures/edge_cases/f1_target_scan_y0.png)

**Figure f1.** A scan of y0 over ±30 mm (801 points, all else fixed), for a core track (blue) and the worst edge track
(red). Left: the target in x. Middle: the slope of the reference end x against y0. Right: the slope of the 12-step end x.

![scan ty0](figures/edge_cases/f2_target_scan_ty0.png)

**Figure f2.** The same scan for ty0 over ±0.01.

Table 3. The scans. A slope jump is the change of the slope between two neighbouring points.

| scan | track | p | range of the target | largest slope jump: reference end | largest slope jump: 12-step end | main network, rms error | corner network, rms error |
|---|---|---|---|---|---|---|---|
| y0 | core | 4.7 GeV | 9 µm | 0.035 µm/mm | 1.9 µm/mm | 1.3 µm | 777 µm |
| y0 | edge | 3.4 GeV | 10,288 µm | 1.35 µm/mm | 143 µm/mm | 10,197 µm | 3,862 µm |
| ty0 | core | 4.7 GeV | 5 µm | 35 µm/rad | 1,250 µm/rad | 0.6 µm | 765 µm |
| ty0 | edge | 3.4 GeV | 8,821 µm | 4,550 µm/rad | 278,000 µm/rad | 10,723 µm | 3,813 µm |

- The reference end state is a **smooth** function of the start. Its slope has no jumps.
- The 12-step end state is **piecewise smooth**. Its slope jumps: 24 jumps above 5 µm/mm in 60 mm of y0 (the large ones
  about every 10 mm), and 17 in 20 mrad of ty0 (about one every 1.2 mrad).
- The jumps come from the trilinear map. Its field is continuous, but its derivative jumps at every 100 mm cell face.
  Each of the 36 field reads crosses cell faces as the start moves. Each crossing puts a kink in s12.
- The reference integrates through the faces with 4,000 steps, so its kinks average out.
- So the target (reference − s12) carries the kinks of s12. In the corner the kinks are 100× larger than in the core
  (143 against 1.9 µm/mm), because the field there changes fastest across the cell faces.
- The same holds in float and double. It is not rounding.
- A tanh network is smooth. It cannot follow a function with a kink every few mm in each of 5 inputs.

### 2b. The corner targets are far outside the range the network is scaled for

![scaled target](figures/edge_cases/g_scaled_target.png)

**Figure g.** |u|, the target in network units, for core and corner tracks (x and ty). Grey: |u| < 3.

Table 4. |u|, median / 99 % / largest.

| tracks | x | y | tx | ty |
|---|---|---|---|---|
| core (\|y5\| ≤ 700) | 2.2 / 6.4 / 14 | 0.6 / 6.3 / 24 | 2.4 / 5.6 / 15 | 0.6 / 9.5 / 31 |
| corner (\|y5\| > 700) | 11 / 683 / 1,260 | 18 / 7,070 / 12,000 | 6.6 / 367 / 573 | 10 / 2,150 / 4,260 |

- σ_in and σ_out are set from the whole training set, which is 94 % core.
- In those units a core target is of order 1–10. A corner target reaches 1,000–12,000.
- The last layer must produce values 1,000× its usual range for 2–3 % of the tracks, from smooth hidden units.

### 2c. The loss gives the corner little weight, and the tail weight takes it from the core

The pseudo-Huber loss of a track is √(1 + r²) − 1 with r = error / δ, and δ = the median |error| of the round before
(here δ = 2 µm in x and y). Its gradient per track is at most 1/δ, whatever the size of the error.

| on the 108,915 training tracks (main network) | share of the tracks | share of the loss gradient |
|---|---|---|
| corner (\|y5\| > 700) | 6.0 % | 11.7 % |
| corner, with the tail weight (1 → 20 between 500 and 900 mm) | 6.0 % | 58.4 % |
| \|y5\| > 500, with the tail weight | – | 77.7 % |

- Without a weight, a corner track with a 10 mm error pulls no harder than a core track with a 10 µm error. 59 % of the corner x
  residuals are beyond 10 δ, in the flat part of the loss.
- With the weight, the corner takes 58 % of the gradient and the region above 500 mm takes 78 %.
- The network then spends its capacity on a target it cannot fit (2a), and the core gets worse: the median rose from
  1.42 to 3.9 µm.

### 2d. Data: the made tracks are near-copies, and more data does not help

| distance to the nearest real corner track, in units of the spread of each start component | median | 90 % |
|---|---|---|
| a real track to the nearest other real track | 0.132 | 0.243 |
| a made track to the nearest real track | 0.091 | 0.132 |

- The 90,000 made tracks lie closer to a real track than real tracks lie to each other. They are near-copies.
- Their jitter in y0 is 22 mm, about 2 kinks wide. So each made track still falls into new kinks, and it brings new
  information about where the kinks are. It brings no smooth rule that a network can use between them.
- The 4,000-step RK4 reference has 1.3 mm steps, far below the 100 mm cell. It resolves the kinks: with 16,000 and
  64,000 steps the worst track's reference end does not change (0.00 µm).

Table 5. The stage-3 corner network on its own training tracks and on validation (|y5| > 700 mm, radial error, µm).

| network | real training tracks: median / 99 % | made training tracks | validation |
|---|---|---|---|
| corner 2x64 | 49 / 2,836 | 49 / 3,021 | 49 / 3,567 |
| corner 2x32 | 63 / 4,366 | 62 / 4,549 | 64 / 5,081 |
| main 2x64 | 49 / 10,098 | 61 / 9,711 | 61 / 9,124 |

- The corner network is as wrong on its training tracks as on new tracks. It underfits; it does not overfit.

### 2e. Capacity: a network can memorise 1,000 corner tracks, but not generalise

![capacity](figures/edge_cases/i_capacity.png)

**Figure i.** Full-batch L-BFGS on 1,000 real corner training tracks (|y5| > 700 mm), 6,000 iterations, squared loss.
Left: training median. Right: median on the 859 corner validation tracks. Red: the kinked target (reference − s12).
Blue: a smooth target (reference − the straight line from s0, no field reads). Dashed 2x64, solid 2x256.

Table 6. 1,000 real corner training tracks, 6,000 L-BFGS iterations; validation on 859 corner tracks (|y5| > 700 mm).

| target | network | rms of the target | training rms error | relative | training median | validation median | validation 99 % |
|---|---|---|---|---|---|---|---|
| kinked (reference − s12) | 2x64 | 2.6 mm | 62 µm | 2.3 % | 40 µm | 175 µm | 11.4 mm |
| kinked (reference − s12) | 2x256 | 2.6 mm | 47 µm | 1.8 % | 33 µm | 290 µm | 9.4 mm |
| smooth (reference − straight line) | 2x64 | 904 mm | 3.0 mm | 0.33 % | 1.4 mm | 1.8 mm | 23 mm |
| smooth (reference − straight line) | 2x256 | 904 mm | 2.7 mm | 0.30 % | 1.1 mm | 1.6 mm | 23 mm |

In short:

- On the kinked target, 2x64 reaches a training median of 40 µm and 2x256 of 33 µm: they nearly memorise the 1,000 tracks.
- On new corner tracks the median is 175 µm (2x64) and 290 µm (2x256), and the 99 % is 9–11 mm. The larger network
  generalises worse. That is memorising, not learning.
- The smooth target is about 340× larger (it is the whole bending), so its absolute errors are millimetres. Relative to its
  size it is learned about 30× better on new tracks (validation median 0.2 % of the target rms, against 6.6 % for the
  kinked target).
- With 1,000 tracks the network memorises (2e). With 100,000 tracks it underfits (2d). Both point to the same cause:
  the target is not a smooth function of the start.

### 2f. The learning curves of the four stage-3 runs

![learning curves](figures/edge_cases/h_learning_curves.png)

**Figure h.** Left: the training loss at the end of each round. Right: the 99 % of the corner validation tracks (|y5| > 700).

| run | rounds | best round | corner 99 %: round 1 | best round | last round |
|---|---|---|---|---|---|
| corner 2x64 | 45 | 26 | 8,182 µm | 3,567 µm | 3,623 µm |
| corner 2x32 | 56 | 28 | 9,273 µm | 5,081 µm | 4,677 µm |
| tail-weighted 2x64 | 104 | 96 | 13,510 µm | 11,533 µm | 11,473 µm |
| tail-weighted 2x32 | 72 | 45 | 13,595 µm | 13,173 µm | 12,886 µm |

- The corner networks gain 2× in their first 25 rounds and then stop.
- The tail-weighted networks barely move the corner at all (13.5 → 11.5 mm).
- The training loss is not comparable from round to round: δ is set again at the start of every round.

## 3. Conclusion

- **Root cause.** The trilinear field map has derivative jumps at every 100 mm cell face. A fixed-step integrator that
  reads the field at a few points turns them into kinks of its end state as a function of the start state. The true
  end state (the reference) has no such kinks. The network is asked to learn "smooth minus kinked", which is kinked.
- **Why the upper corner.** There the field near the pole changes fastest from cell to cell. On the upper paths the
  slope of By varies twice as much as on the lower paths, so the kinks are largest there (2–3 % of tracks).
- **Why training fails.** A smooth network cannot represent a kink every few mm in each of five inputs (2a). The corner targets
  are 1,000× outside the network's scale (2b). The loss caps the pull of every track, and weighting the tail only moves
  capacity away from the core (2c). More made data does not help (2d). With few tracks the network memorises and with
  many it underfits (2e, 2d).

What follows, in order of evidence:

| option | what it does to the kinks | evidence here |
|---|---|---|
| more fixed steps in the corner (the 48-step rule) | 4× more reads make the largest kink ~3× smaller (54 against 143 µm/mm) and the error between kinks far smaller | corner 99 % 0.6–0.7 mm, best of all candidates without the ARKN |
| step planes on the grid in z | none: the kinks come from the reads crossing faces in x and y as well as z | measured: no gain (`results/tail_grid_alignment.txt`) |
| a cell-aware input (the position of the reads in their cells) | would tell the network where the kinks are; 36 reads × 3 coordinates | not tried; large input, unlikely to be cheap |
| a smooth start (a start state with no field reads, or one from a smooth field) | the target becomes smooth, but much larger | 1,000-track test: 30× better relative error, but mm absolute; not tried at scale |

The 48-step rule stays the best answer for the corner today.

## Files

| file | what |
|---|---|
| `python/edge_study.py` | sections 1, 2a–2d, 2f; writes `figures/edge_cases/*`, `results/edge_study.txt`, `results/edge_clusters.csv`, `results/edge_worst1pc.csv` |
| `python/edge_asymmetry.py` | table 2, figure a5; `results/edge_asymmetry.txt` |
| `python/edge_capacity.py` | section 2e, figure i; `results/edge_capacity.txt` (TE env, torch, 4 threads) |
| `results/edge_train_val_gap.txt` | table 5 |
