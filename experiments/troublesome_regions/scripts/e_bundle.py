"""E: the bundle for GitHub (< 40 MB): thinned paths (every second plane plus both ends) and a small Allen file."""
import os
import shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.join(HERE, "..")
OUT = os.path.join(TOP, "bundle")
os.makedirs(OUT, exist_ok=True)

for f in ["cubic_test.npz", "field_profile_axis.csv", "field_slices.npz", "geometry.txt"]:
    shutil.copy2(os.path.join(TOP, f), OUT)

c = np.load(os.path.join(TOP, "cubic_traj.npz"))
Z = c["z_mm"]
keep = np.unique(np.r_[0, np.arange(1, len(Z), 2), len(Z) - 1])  # 2648.2, 2650, 2750, ..., 7750, 7826
print("planes kept", len(keep), Z[keep][:3], "...", Z[keep][-3:])
np.savez_compressed(os.path.join(OUT, "cubic_traj_100mm.npz"), z_mm=Z[keep], plane_index=keep,
                    x_mm=c["x_mm"][:, keep], y_mm=c["y_mm"][:, keep], field_map=c["field_map"], step_mm=c["step_mm"])

a = np.load(os.path.join(TOP, "allen_val.npz"))
path_keys = {"z_mm", "x_mm", "y_mm", "tx", "ty"}
np.savez_compressed(os.path.join(OUT, "allen_val_small.npz"), **{k: a[k] for k in a.files if k not in path_keys})
e = a["err_allen_um"]
n = len(e)
worst = np.argsort(e)[::-1][: int(np.ceil(0.10 * n))]
rest = np.setdiff1d(np.arange(n), worst)
rand = np.random.default_rng(20261203).choice(rest, 2000, replace=False)
idx = np.sort(np.r_[worst, rand])
np.savez_compressed(os.path.join(OUT, "allen_traj_100mm.npz"), track_index=idx, is_worst10pc=np.isin(idx, worst),
                    worst10pc_threshold_um=e[worst].min(), z_mm=a["z_mm"][keep], plane_index=keep,
                    x_mm=a["x_mm"][idx][:, keep], y_mm=a["y_mm"][idx][:, keep], err_allen_um=e[idx],
                    field_map="v8r1_up (linear)", random_seed=20261203)
print("allen paths: %d worst (>= %.2f um) + %d random = %d tracks" % (len(worst), e[worst].min(), len(rand), len(idx)))
