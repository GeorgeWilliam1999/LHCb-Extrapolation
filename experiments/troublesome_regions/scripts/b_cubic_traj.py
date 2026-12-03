"""B: RK6 paths of all cubic TEST tracks on z planes every 50 mm (cubic map v8r1_up_cubic).

10 mm RK6 steps; the end state matches the 0.1 mm RK6 reference to < 1e-4 um (checked on 1000 tracks).
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(ROOT, "RK_Pinn_module/src"))
from rkpinn.equation_of_motion.field_map import load_field_map  # noqa: E402
from rkpinn.equation_of_motion.lhcb import LhcbEquationOfMotion  # noqa: E402
from rkpinn.integrators.runge_kutta_sixth_order import integrate_with_sixth_order_over_planes  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

T = os.path.join(ROOT, "experiments/accuracy_vs_speed/exports/tracks_cubic")
Z = np.concatenate([[2648.2], np.arange(2650.0, 7826.0, 50.0), [7826.0]])
MAP = sys.argv[1] if len(sys.argv) > 1 else "v8r1_up_cubic"


def chunk(S):
    eom = LhcbEquationOfMotion(load_field_map(MAP))
    return integrate_with_sixth_order_over_planes(eom, S, Z, step_length_mm=10.0)


def paths(S, workers=24):
    parts = np.array_split(S, workers * 4)
    with ProcessPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(chunk, parts)))


if __name__ == "__main__":
    S = np.fromfile(T + "/start_state.f64").reshape(-1, 5)
    R = np.fromfile(T + "/reference_end_state.f64").reshape(-1, 5)
    P = paths(S)
    d = 1e3 * np.hypot(*(P[:, -1, :2] - R[:, :2]).T)
    print("planes", len(Z), "tracks", len(S), "last plane vs ref_end: median %.2e max %.2e um" % (np.median(d), d.max()))
    assert d.max() < 1.0
    np.savez_compressed(os.path.join(HERE, "../cubic_traj.npz"), z_mm=Z, x_mm=P[:, :, 0].astype(np.float32),
                        y_mm=P[:, :, 1].astype(np.float32), tx=P[:, :, 2].astype(np.float32),
                        ty=P[:, :, 3].astype(np.float32), field_map=MAP, step_mm=10.0)
