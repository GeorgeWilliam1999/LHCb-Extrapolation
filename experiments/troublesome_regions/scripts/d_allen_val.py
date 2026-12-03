"""D: the Allen magnet-crossing tool as shipped on all 13,684 LINEAR validation tracks (track set afc61a558211),
plus its paths: RK6 on the linear map v8r1_up on the same 50 mm z planes as cubic_traj.npz.

Shipped tool = weights/linear_nystrom_12_2x64_rule48.json: 12 Nystrom steps + network (2x64), and 48 plain
Nystrom steps when |y0 + ty0 (5000 - z0)| > 700 mm or the state is outside the training box; ARKN never called.
Runs the local compiled program allen_nn/build/<node>/an (float), read-only on the allen_nn worktree.
"""
import os
import socket
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = "/data/bfys/gscriven/worktrees/allen_nn/Fast_extrapolator/allen_nn"
PROGRAM = os.path.join(AN, "build", socket.gethostname().split(".")[0], "an")
VAL = "/data/bfys/gscriven/fast_extrapolator_store/exports/tracks_linear/splits/validation"
TMP = sys.argv[1]  # a scratch folder outside the project
Z0, Z1 = 2648.2, 7826.0
METHODS = dict(allen="tool:" + AN + "/weights/linear_nystrom_12_2x64_rule48.json",
               network_no_rule="tool:" + AN + "/weights/linear_nystrom_12_2x64.json:fallback=1e30",
               nystrom12="nystrom:12", nystrom48="nystrom:48", arkn="arkn")


def run(method, states):
    with tempfile.TemporaryDirectory(dir=TMP) as w:
        f = lambda n: os.path.join(w, n)  # noqa: E731
        np.ascontiguousarray(states, dtype=np.float64).tofile(f("s.f64"))
        subprocess.run([PROGRAM, "run", "method=" + method, "precision=float", "map=v8r1_up", "states=" + f("s.f64"),
                        "out=" + f("o.f64"), "jac=" + f("j.f64"), "counts=" + f("c.i64"),
                        "z_in=%r" % Z0, "z_out=%r" % Z1], check=True, stdout=subprocess.DEVNULL)
        return np.fromfile(f("o.f64")).reshape(-1, 5), np.fromfile(f("c.i64"), dtype=np.int64).reshape(-1, 4)


if __name__ == "__main__":
    S = np.fromfile(VAL + "/start_state.f64").reshape(-1, 5)
    R = np.fromfile(VAL + "/reference_end_state.f64").reshape(-1, 5)
    P = np.fromfile(VAL + "/momentum_gev.f64")
    out = dict(start=S, p_gev=P, ref_end=R[:, :4], z0_mm=Z0, z1_mm=Z1, map="v8r1_up (trilinear)",
               track_set="afc61a558211 validation", tool_weights=METHODS["allen"])
    y5 = S[:, 1] + S[:, 3] * (5000.0 - Z0)
    out["corner_rule_applies"] = np.abs(y5) > 700.0
    for k, m in METHODS.items():
        E, C = run(m, S)
        e = 1e3 * np.hypot(*(E[:, :2] - R[:, :2]).T)
        out["err_%s_um" % k] = e
        if k == "allen":
            out["allen_end"] = E[:, :4]
            out["allen_field_reads"] = C[:, 0]
        print("%-16s median %8.3f q95 %8.2f q99.9 %9.1f max %9.1f um" % (k, np.median(e), np.percentile(e, 95),
                                                                        np.percentile(e, 99.9), e.max()), flush=True)
    print("corner rule applies to %d tracks (%.2f %%)" % (out["corner_rule_applies"].sum(),
                                                         100 * out["corner_rule_applies"].mean()))
    sys.argv = [sys.argv[0], "v8r1_up"]
    import b_cubic_traj as b  # noqa: E402
    b.MAP = "v8r1_up"
    T = b.paths(S)
    d = 1e3 * np.hypot(*(T[:, -1, :2] - R[:, :2]).T)
    print("RK6 linear paths: last plane vs ref_end median %.2e max %.2e um" % (np.median(d), d.max()))
    out.update(z_mm=b.Z, x_mm=T[:, :, 0].astype(np.float32), y_mm=T[:, :, 1].astype(np.float32),
               tx=T[:, :, 2].astype(np.float32), ty=T[:, :, 3].astype(np.float32),
               traj_last_plane_vs_ref_um=d)
    np.savez_compressed(os.path.join(HERE, "../allen_val.npz"), **out)
