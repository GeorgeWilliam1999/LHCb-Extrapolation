# Troublesome regions: exports (2026-12-03)

Read-only exports for heat maps of the bad start/end regions and 3D path tubes. No farm jobs. Conda env TE, stbc-i2.
Plots are made elsewhere from these files. All errors are radial end-point errors sqrt(dx^2 + dy^2) at z1 = 7826 mm, in um.
State columns: (x mm, y mm, tx, ty, q/p) with q/p stored as 0.299792458 * charge / (p in GeV). z0 = 2648.2 mm.

| Script (scripts/) | Output | Content |
|---|---|---|
| `a_cubic_test.py` | `cubic_test.npz` | cubic TEST split, track set 5558be31abeb, 13,447 tracks: start, p_gev, ref_end (RK6 0.1 mm, cubic), err_<model> for net1_chain_64x2, net2_one_call_2x64, net3_nystrom12_2x64, net4_path_alone, lhcb_adaptive_tol5, nystrom_19 (from `../low_momentum_residuals/per_track`) |
| `b_cubic_traj.py` | `cubic_traj.npz` | RK6 (10 mm steps) paths of all 13,447 tracks on the cubic map: z_mm (106 planes: 2648.2, 2650, 2700, ..., 7800, 7826), x_mm, y_mm, tx, ty (n, 106) float32 |
| `c_field_profile.py` | `field_profile_axis.csv`, `field_slices.npz` | cubic map v8r1_up_cubic: Bx, By, Bz, abs B at x=y=0, z = 0..10000 step 50; abs B and By on x in [-3200, 3200], y in [-2500, 2500] (50 mm) at z = 3000..7000 step 1000 |
| `d_allen_val.py <tmpdir>` | `allen_val.npz` | Allen magnet-crossing tool as shipped (`linear_nystrom_12_2x64_rule48.json`, local binary `allen_nn/build/stbc-i2/an`, float) on the 13,684 LINEAR VALIDATION tracks of track set afc61a558211; err for allen, network_no_rule, nystrom12, nystrom48, arkn; corner_rule_applies; RK6 linear-map paths on the same 106 planes |
| (by hand) | `geometry.txt` | detector plane z with sources |

Checks (logs/):
- cubic_test medians: net1 0.726, net2 4.422, net3 1.727, net4 523.453, LHCb adaptive 3.209, Nystrom 19 1.689 um.
- cubic_traj last plane vs ref_end: median 2.6e-6, max 3.0e-5 um. allen_val paths vs the RK4-4000 linear reference: median 5.8e-5, max 0.51 um.
- allen_val vs `allen_nn/results/edge_worst1pc.csv` (137 tracks): network, Nystrom 12/48, ARKN errors agree to < 0.05 um.

## bundle/ (for GitHub, 11 MB; made by `scripts/e_bundle.py`)

| File | Content |
|---|---|
| `cubic_test.npz` | as above |
| `cubic_traj_100mm.npz` | x_mm, y_mm (float32, n x 54) of all 13,447 cubic tracks on 54 planes: z0 = 2648.2, 2650, 2750, ..., 7750, z1 = 7826 mm; plane_index = columns kept from cubic_traj.npz |
| `allen_val_small.npz` | allen_val.npz without the path arrays (z_mm, x_mm, y_mm, tx, ty) |
| `allen_traj_100mm.npz` | x_mm, y_mm on the same 54 planes for 3,369 linear validation tracks: the worst 10 % by err_allen_um (1,369 tracks, >= 14.03 um) plus 2,000 random others (seed 20261203); track_index = rows in allen_val_small.npz, is_worst10pc flags the worst set |
| `field_profile_axis.csv`, `field_slices.npz`, `geometry.txt` | as above |

The full 106-plane files (cubic_traj.npz, allen_val.npz) stay local; they are too large for the repo.
