"""C: the cubic field map v8r1_up_cubic along the beam axis and on five (x, y) slices."""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(ROOT, "RK_Pinn_module/src"))
from rkpinn.equation_of_motion.field_map import load_field_map, corners_of_field_map  # noqa: E402

B = load_field_map("v8r1_up_cubic")
print("map:", B.description(), "| corners:", corners_of_field_map(B))
z = np.arange(0.0, 10000.0 + 1, 50.0)
Bx, By, Bz = [np.asarray(c, dtype=np.float64) for c in B(np.zeros_like(z), np.zeros_like(z), z)]
np.savetxt(os.path.join(HERE, "../field_profile_axis.csv"), np.c_[z, Bx, By, Bz, np.sqrt(Bx**2 + By**2 + Bz**2)],
           delimiter=",", header="z_mm,Bx_T,By_T,Bz_T,absB_T", comments="", fmt="%.6g")
print("By at x=y=0: min %.4f T at z=%g mm" % (By.min(), z[By.argmin()]))

x = np.arange(-3200.0, 3200.0 + 1, 50.0)
y = np.arange(-2500.0, 2500.0 + 1, 50.0)
X, Y = np.meshgrid(x, y, indexing="ij")
zs = np.array([3000.0, 4000.0, 5000.0, 6000.0, 7000.0])
out = dict(x_mm=x, y_mm=y, z_mm=zs, layout="absB[k, i, j] = |B| at (x_mm[i], y_mm[j], z_mm[k]) in tesla; By likewise",
           field_map="v8r1_up_cubic")
absB, By_s = [], []
for zk in zs:
    bx, by, bz = [np.asarray(c).reshape(X.shape) for c in B(X.ravel(), Y.ravel(), np.full(X.size, zk))]
    absB.append(np.sqrt(bx**2 + by**2 + bz**2)), By_s.append(by)
out["absB_T"] = np.array(absB, dtype=np.float32)
out["By_T"] = np.array(By_s, dtype=np.float32)
np.savez_compressed(os.path.join(HERE, "../field_slices.npz"), **out)
print("slices", out["absB_T"].shape, "max |B| per slice", np.round(out["absB_T"].reshape(5, -1).max(1), 3))
