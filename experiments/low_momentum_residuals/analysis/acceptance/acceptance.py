"""Are the tail tracks pushed out of acceptance?  Read only; writes into this folder.

Tracks: TEST split of track set 5558be31abeb (13,447), cubic map v8r1_up, 2648.2 -> 7826 mm.
Path: the RK6 reference states on the 257 stored planes (rkpinn_store/tracks/5558be31abeb/tracks.npz).
Per-model end states: ../../per_track/<short_name>.npz.

    python acceptance.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PER_TRACK = os.path.join(HERE, "..", "..", "per_track")
STORE = "/data/bfys/gscriven/rkpinn_store/tracks/5558be31abeb/tracks.npz"
Z0, Z_Y5M = 2648.2, 5000.0
# field map v8r1_up: 81 x 81 x 146 points, 100 mm cells, lowest corner (-4000, -4000, -500) mm
MAP_X, MAP_Y = (-4000.0, 4000.0), (-4000.0, 4000.0)
# SciFi T1 outer edges at the end plane
SCIFI_X, SCIFI_Y = 3186.0, 2425.0
MODELS = [("net1_chain_64x2", "N1 64x2"), ("net3_nystrom12_2x64", "N3 K12"), ("nystrom_19", "Ny19"),
          ("poly_deg9", "Poly9"), ("lhcb_adaptive_tol5", "LHCb5")]

with np.load(STORE) as f:
    planes = f["planes_mm"]
    path = f["test.reference_states_on_planes"]
    start = f["test.start_state"]
    true_fibre = f["test.true_state_on_own_fibre_plane"]
    own_fibre_z = f["test.own_fibre_plane_mm"]
N = len(start)

per = {s: np.load(os.path.join(PER_TRACK, s + ".npz")) for s, _ in MODELS}
ref = per["nystrom_19"]
assert np.allclose(ref["start"], start[:, :ref["start"].shape[1]]) and np.allclose(ref["ref_end"], path[:, -1, :ref["ref_end"].shape[1]]), "row order differs"
p = ref["p_gev"]

x, y = path[:, :, 0], path[:, :, 1]
max_x, max_y = np.abs(x).max(1), np.abs(y).max(1)
end = path[:, -1]
leaves_map = ((x < MAP_X[0]) | (x > MAP_X[1]) | (y < MAP_Y[0]) | (y > MAP_Y[1])).any(1)
out_scifi = (np.abs(end[:, 0]) > SCIFI_X) | (np.abs(end[:, 1]) > SCIFI_Y)
out_scifi_true = (np.abs(true_fibre[:, 0]) > SCIFI_X) | (np.abs(true_fibre[:, 1]) > SCIFI_Y)
# nearest the box gets: smallest margin to the SciFi edge over x and y at the end plane
margin = np.minimum(SCIFI_X - np.abs(end[:, 0]), SCIFI_Y - np.abs(end[:, 1]))
y5 = start[:, 1] + start[:, 3] * (Z_Y5M - Z0)
region_a = (np.abs(y5) > 600) | (np.abs(start[:, 3]) > 0.2)

rows, tails = [], {}
def row(name, m):
    n = int(m.sum())
    rows.append(dict(group=name, tracks=n,
                     share_end_outside_scifi=out_scifi[m].mean(), share_true_fibre_outside_scifi=out_scifi_true[m].mean(),
                     share_path_leaves_map=leaves_map[m].mean(), share_path_leaves_magnet_aperture=np.nan,
                     share_inside_everything=(~out_scifi[m] & ~leaves_map[m]).mean(),
                     share_in_region_a=region_a[m].mean(), share_p_below_3gev=(p[m] < 3).mean(),
                     median_p_gev=np.median(p[m]),
                     median_end_abs_x_mm=np.median(np.abs(end[m, 0])), median_end_abs_y_mm=np.median(np.abs(end[m, 1])),
                     median_max_abs_y_mm=np.median(max_y[m]), median_max_abs_x_mm=np.median(max_x[m]),
                     median_end_abs_ty=np.median(np.abs(end[m, 3])),
                     max_end_abs_y_mm=np.abs(end[m, 1]).max(), max_end_abs_x_mm=np.abs(end[m, 0]).max(),
                     median_margin_to_scifi_edge_mm=np.median(margin[m]), min_margin_to_scifi_edge_mm=margin[m].min(),
                     share_margin_below_200mm=(margin[m] < 200).mean()))
row("all", np.ones(N, bool))
row("region A", region_a)
for s, lab in MODELS:
    d = per[s]["pred_end"][:, :2] - per[s]["ref_end"][:, :2]
    r = np.hypot(d[:, 0], d[:, 1])
    t = r >= np.quantile(r, 0.95)
    tails[lab] = t
    row("tail " + lab, t)

import csv
os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
with open(os.path.join(HERE, "tables", "acceptance_of_tail_tracks.csv"), "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0]))
    w.writeheader()
    for r_ in rows:
        w.writerow({k: (("%.4g" % v) if isinstance(v, float) else v) for k, v in r_.items()})
for r_ in rows:
    print("%-12s n=%5d outSciFi=%.3f outSciFiTrue=%.3f leavesMap=%.3f inside=%.3f regA=%.2f p<3=%.2f medP=%.2f "
          "end|x|=%.0f end|y|=%.0f max|y|=%.0f |ty|=%.3f max end|y|=%.0f max end|x|=%.0f medMargin=%.0f minMargin=%.0f m<200=%.3f" % (
        r_["group"], r_["tracks"], r_["share_end_outside_scifi"], r_["share_true_fibre_outside_scifi"],
        r_["share_path_leaves_map"], r_["share_inside_everything"], r_["share_in_region_a"], r_["share_p_below_3gev"],
        r_["median_p_gev"], r_["median_end_abs_x_mm"], r_["median_end_abs_y_mm"], r_["median_max_abs_y_mm"],
        r_["median_end_abs_ty"], r_["max_end_abs_y_mm"], r_["max_end_abs_x_mm"],
        r_["median_margin_to_scifi_edge_mm"], r_["min_margin_to_scifi_edge_mm"], r_["share_margin_below_200mm"]))
print("max |x|, |y| along any path: %.0f %.0f mm; own fibre plane z range %.1f-%.1f" % (
    max_x.max(), max_y.max(), own_fibre_z.min(), own_fibre_z.max()))
print("tail overlap Ny19 & N3 K12: %d of %d" % ((tails["Ny19"] & tails["N3 K12"]).sum(), tails["Ny19"].sum()))

fig, ax = plt.subplots(figsize=(7.5, 6.2))
ax.scatter(end[:, 0], end[:, 1], s=1.5, c="0.75", lw=0, label="all test tracks (%d)" % N, rasterized=True)
for lab, col, mk in (("Ny19", "#d62728", "o"), ("N3 K12", "#1f77b4", "x")):
    t = tails[lab]
    ax.scatter(end[t, 0], end[t, 1], s=9 if mk == "o" else 12, c=col, marker=mk, lw=0.8 if mk == "x" else 0,
               alpha=0.8, label="worst 5 %% radial error, %s (%d)" % (lab, t.sum()))
ax.add_patch(plt.Rectangle((-SCIFI_X, -SCIFI_Y), 2 * SCIFI_X, 2 * SCIFI_Y, fill=False, ec="k", lw=1.2,
                           label="SciFi T1 outer edge (|x| < 3186, |y| < 2425 mm)"))
ax.add_patch(plt.Rectangle((MAP_X[0], MAP_Y[0]), MAP_X[1] - MAP_X[0], MAP_Y[1] - MAP_Y[0], fill=False, ec="k",
                           ls="--", lw=1.0, label="field-map grid edge (|x|, |y| = 4000 mm)"))
ax.set_xlim(-4300, 4300); ax.set_ylim(-4300, 4300); ax.set_aspect("equal")
ax.set_xlabel("x at z = 7826 mm (RK6 reference) [mm]"); ax.set_ylabel("y at z = 7826 mm (RK6 reference) [mm]")
ax.set_title("End positions of the test tracks and the tail tracks")
ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "end_positions_and_acceptance.png"), dpi=150)
