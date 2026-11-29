"""Why the edge tracks fail mostly on the y > 0 side: the field along the true paths of the corner tracks
(|y at 5 m| > 800 mm), up against down, VALIDATION tracks. Measures, along each path (z 2648 -> 7826 mm,
5 mm samples): the largest |B|, the largest |dBy/dz|, and the total variation of dBy/dz (the sum of the
jumps of the slope of By, which the fixed steps cannot follow), and the 12-step error.

    python allen_nn/python/edge_asymmetry.py   -> results/edge_asymmetry.txt, figures/edge_cases/a5_roughness_up_vs_down.png
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_tools as an  # noqa: E402
import fallback_validation as fv  # noqa: E402
from tail_diagnosis import Field, radial  # noqa: E402

plt.rcParams.update({"font.size": 17, "legend.fontsize": 14})


def main():
    s, ref, p = fv.validation_tracks()
    y5 = s[:, 1] + s[:, 3] * (5000 - an.Z0)
    e12, _, _ = an.run("nystrom:12", s, an.Z0, an.Z1)
    r12 = radial(e12, ref)
    et, _, _ = an.run("tool:" + os.path.join(an.WEIGHTS, "linear_nystrom_12_2x64.json") + ":fallback=1e30", s, an.Z0, an.Z1)
    rt = radial(et, ref)
    field = Field()
    zs = np.linspace(an.Z0, an.Z1, 1036)
    sel = np.where(np.abs(y5) > 800)[0]
    cur, z, pts = s[sel].copy(), zs[0], [s[sel].copy()]
    for zn in zs[1:]:
        cur, _, _ = an.run("reference:2", cur, z, zn, precision="double")
        pts.append(cur)
        z = zn
    P = np.stack(pts, 1)
    B = field(P[..., 0].ravel(), P[..., 1].ravel(), np.broadcast_to(zs, P.shape[:2]).ravel()).reshape(P.shape[:2] + (3,))
    absB = np.linalg.norm(B, axis=-1).max(1)
    dBy = np.gradient(B[..., 1], zs, axis=1) * 1e3
    tv = np.abs(np.diff(dBy, axis=1)).sum(1)
    up = y5[sel] > 0
    lines = ["Corner tracks with |y at 5 m| > 800 mm: %d up, %d down (validation)" % (up.sum(), (~up).sum())]
    lines.append("| side | tracks | tool > 200 um | 12 steps median (um) | largest |B| on path, median (T) | largest |dBy/dz|, median (T/m) | total variation of dBy/dz, median (T/m) | p median (GeV) | x at 5 m median (mm) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for lab, m in (("up (y > 0)", up), ("down (y < 0)", ~up)):
        idx = sel[m]
        lines.append("| %s | %d | %d | %.0f | %.2f | %.2f | %.1f | %.1f | %.0f |" % (
            lab, m.sum(), (rt[idx] > 200).sum(), np.median(r12[idx]), np.median(absB[m]), np.median(np.abs(dBy[m]).max(1)),
            np.median(tv[m]), np.median(p[idx]), np.median(s[idx, 0] + s[idx, 2] * (5000 - an.Z0))))
    c = np.corrcoef(np.log(tv), np.log(r12[sel]))[0, 1]
    lines.append("correlation of log(total variation of dBy/dz) with log(12-step error), all %d: %.2f" % (len(sel), c))
    fig, ax = plt.subplots(figsize=(16.64, 5.6))
    ax.scatter(tv[up], r12[sel][up], s=14, color="#d62728", label="up (y > 0)")
    ax.scatter(tv[~up], r12[sel][~up], s=14, color="#1f77b4", label="down (y < 0)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("total variation of dBy/dz along the true path (T/m)")
    ax.set_ylabel("12-step end-point error (um)")
    ax.set_title("Corner tracks (|y at 5 m| > 800 mm): the rougher the field on the path, the larger the error of the fixed steps", fontsize=14)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(an.FOLDER, "figures", "edge_cases", "a5_roughness_up_vs_down.png"), dpi=100)
    text = "\n".join(lines)
    open(os.path.join(an.FOLDER, "results", "edge_asymmetry.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
