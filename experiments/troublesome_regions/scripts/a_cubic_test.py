"""A: radial end-point errors of six models on the cubic TEST split (track set 5558be31abeb)."""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PT = os.path.join(HERE, "../../low_momentum_residuals/per_track")
OUT = os.path.join(HERE, "../cubic_test.npz")
MODELS = ["net1_chain_64x2", "net2_one_call_2x64", "net3_nystrom12_2x64", "net4_path_alone",
          "lhcb_adaptive_tol5", "nystrom_19"]

base = np.load(os.path.join(PT, MODELS[0] + ".npz"))
out = dict(start=base["start"], p_gev=base["p_gev"], ref_end=base["ref_end"], z0_mm=2648.2, z1_mm=7826.0)
for m in MODELS:
    d = np.load(os.path.join(PT, m + ".npz"))
    assert np.array_equal(d["start"], base["start"]) and np.array_equal(d["ref_end"], base["ref_end"])
    e = 1e3 * np.hypot(*(d["pred_end"][:, :2] - d["ref_end"][:, :2]).T)
    out["err_" + m] = e
    out["name_" + m] = d["name"]
    print("%-22s median %8.3f  q95 %9.3f  max %10.1f um   (%s)" % (m, np.median(e), np.percentile(e, 95), e.max(), d["name"]))
np.savez_compressed(OUT, **out)
