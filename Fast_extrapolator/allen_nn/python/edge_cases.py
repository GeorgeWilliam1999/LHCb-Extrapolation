"""The edge cases of the crossing (no fallback), on the VALIDATION tracks: where they are, why the fixed
steps fail there, and why a network trained on them does not fix them.

    1. where: the field map in the (z, y) plane with the reference paths of the worst tracks; the
       position of every track at z = 5 m coloured by the tool's error; the field across y at the
       magnet entrance.
    2. what the network must learn: for one core track and one edge track, a fine scan of the start
       y0 (all else fixed): the target (reference - 12 Nystrom steps) and what the main and the corner
       network give.
    3. the error by |y at 5 m| for every candidate.

    python allen_nn/python/edge_cases.py     writes figures/edge_*.png, results/edge_cases.txt
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_tools as an  # noqa: E402
import fallback_validation as fv  # noqa: E402
from tail_diagnosis import Field, radial  # noqa: E402

FIG = os.path.join(an.FOLDER, "figures")
RES = os.path.join(an.FOLDER, "results")
NOFB = ":fallback=1e30"
W = lambda n: "tool:" + os.path.join(an.WEIGHTS, n + ".json") + NOFB  # noqa: E731
PLANES = an.Z0 + np.arange(13) * (an.Z1 - an.Z0) / 12


def y5(s):
    return s[:, 1] + s[:, 3] * (5000 - an.Z0)


def paths(s, zs):
    """Reference states of the tracks on the planes zs (RK4, chained plane to plane)."""
    out, cur, z = [s.copy()], s.copy(), an.Z0
    for zn in zs[1:]:
        cur, _, _ = an.run("reference:200", cur, z, zn, precision="double")
        out.append(cur)
        z = zn
    return np.stack(out, 1)  # (n, planes, 5)


def main():
    s, ref, p = fv.validation_tracks()
    field = Field()
    lines = []
    err = {}
    for name, spec in (("main", W("linear_nystrom_12_2x64")), ("nystrom12", "nystrom:12"), ("arkn", "arkn"),
                       ("corner", W("stage3_corner_12_2x64")), ("tailw", W("stage3_tailw_12_2x64")),
                       ("nystrom48", "nystrom:48")):
        e, _, _ = an.run(spec, s, an.Z0, an.Z1)
        err[name] = radial(e, ref)
    t = err["main"]
    bad = t > 200
    yy = y5(s)
    xx = s[:, 0] + s[:, 2] * (5000 - an.Z0)

    # classes of the edge tracks
    lines.append("Validation tracks %d; tool (main network, no fallback) above 200 um: %d" % (len(s), bad.sum()))
    up, down = bad & (yy > 0), bad & (yy < 0)
    lines.append("  heading up (y at 5 m > 0): %d; heading down: %d" % (up.sum(), down.sum()))
    for lo, hi in ((0, 600), (600, 800), (800, 1000), (1000, 1200), (1200, 2000)):
        for sign, lab in ((1, "up"), (-1, "down")):
            m = (np.sign(yy) == sign) & (np.abs(yy) >= lo) & (np.abs(yy) < hi)
            if m.sum():
                lines.append("  |y5| %4d-%4d %-4s: n %5d, > 200 um %4d (%5.1f %%), median %7.1f um, 99 %% %8.0f um" % (
                    lo, hi, lab, m.sum(), (t[m] > 200).sum(), 100 * (t[m] > 200).mean(), np.median(t[m]),
                    np.percentile(t[m], 99)))
    lines.append("  momentum of the edge tracks: median %.1f GeV, 90 %% below %.1f GeV" % (np.median(p[bad]), np.percentile(p[bad], 90)))

    # 1a. the field in (z, y) at x = 0 and x = x of the edge tracks, with paths
    zs = np.linspace(an.Z0, an.Z1, 60)
    worst = np.argsort(t)[::-1][:60]
    core = np.where((np.abs(yy) < 500) & (t < 5))[0][:60]
    pw, pc = paths(s[worst], zs), paths(s[core], zs)
    zg = np.linspace(2000, 8500, 326)
    yg = np.linspace(-1800, 1800, 361)
    Z, Y = np.meshgrid(zg, yg)
    fig, axes = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
    for ax, xval in zip(axes, (0.0, float(np.median(np.abs(pw[:, 25, 0]))))):
        B = field(np.full(Z.size, xval), Y.ravel(), Z.ravel()).reshape(Z.shape + (3,))
        im = ax.pcolormesh(Z, Y, np.linalg.norm(B, axis=-1), cmap="magma", vmin=0, vmax=2.5, shading="auto")
        for k in range(len(pc)):
            ax.plot(zs, pc[k, :, 1], color="#7fd3ff", lw=0.8, alpha=0.7)
        for k in range(len(pw)):
            ax.plot(zs, pw[k, :, 1], color="#7CFC00", lw=1.0, alpha=0.9)
        for zp in PLANES:
            ax.axvline(zp, color="w", lw=0.5, alpha=0.5)
        ax.set_ylabel("y (mm)")
        ax.set_title("|B| at x = %.0f mm; green: the 60 worst validation tracks, blue: 60 core tracks (paths projected on y-z);"
                     " white: the 12 step planes" % xval, fontsize=9)
        fig.colorbar(im, ax=ax, label="|B| (T)")
    axes[1].set_xlabel("z (mm)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "edge_field_paths.png"), dpi=120)
    plt.close(fig)

    # 1b. where in the detector: the position at z = 5 m, coloured by the error
    fig, ax = plt.subplots(figsize=(10, 8))
    o = np.argsort(t)
    sc = ax.scatter(xx[o], yy[o], c=np.clip(t[o], 0.3, 3e4), s=4, cmap="viridis", norm=LogNorm(1, 3e4))
    fig.colorbar(sc, ax=ax, label="radial end-point error of the tool, um (log)")
    ax.add_patch(plt.Rectangle((-2000, 700), 4000, 1300, fill=False, ls="--", color="r"))
    ax.add_patch(plt.Rectangle((-2000, -2000), 4000, 1300, fill=False, ls="--", color="r"))
    ax.set_xlim(-2100, 2100)
    ax.set_ylim(-1500, 1500)
    ax.set_xlabel("x of the straight line at z = 5 m (mm)")
    ax.set_ylabel("y of the straight line at z = 5 m (mm)")
    ax.set_title("13,684 validation tracks at z = 5 m (the middle of the magnet), coloured by the error;\nred dashes: |y| > 700 mm, where the corner rule acts", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "edge_where.png"), dpi=130)
    plt.close(fig)

    # 1c. the field across y at the entrance, x = 0 and x = 500
    ys = np.linspace(-1500, 1500, 601)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, xval in zip(axes, (0, 500)):
        for zv in (3900, 4200, 4400, 4800, 5500):
            B = field(np.full_like(ys, xval), ys, np.full_like(ys, zv))
            ax.plot(ys, np.linalg.norm(B, axis=1), label="z = %d mm" % zv)
        ax.set_xlabel("y (mm)")
        ax.set_title("|B| across y at x = %d mm" % xval, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("|B| (T)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "edge_field_across_y.png"), dpi=130)
    plt.close(fig)
    for zv in (4200, 4400):
        B = field(np.zeros(3), np.array([-1200.0, 0.0, 1200.0]), np.full(3, float(zv)))
        lines.append("  |B| at z = %d, x = 0: y = -1200: %.2f T, y = 0: %.2f T, y = +1200: %.2f T" % ((zv,) + tuple(np.linalg.norm(B, axis=1))))

    # 2. scans of y0: what the network must learn
    def scan(i, half=30.0, n=601):
        d = np.linspace(-half, half, n)
        ss = np.repeat(s[i:i + 1], n, 0)
        ss[:, 1] += d
        r, _, _ = an.run("reference:4000", ss, an.Z0, an.Z1, precision="double")
        st, _, _ = an.run("nystrom:12", ss, an.Z0, an.Z1)
        m, _, _ = an.run(W("linear_nystrom_12_2x64"), ss, an.Z0, an.Z1)
        c, _, _ = an.run(W("stage3_corner_12_2x64"), ss, an.Z0, an.Z1)
        return d, (r - st)[:, 0] * 1e3, (m - st)[:, 0] * 1e3, (c - st)[:, 0] * 1e3
    i_edge = int(worst[0])
    i_core = int(core[0])
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for row, (i, lab) in enumerate(((i_core, "a core track"), (i_edge, "the worst edge track"))):
        d, tgt, mn, cn = scan(i)
        ax = axes[row, 0]
        ax.plot(d, tgt, "k", lw=1.6, label="target: reference - 12 steps")
        ax.plot(d, mn, color="#1f77b4", lw=1.2, label="main network")
        ax.plot(d, cn, color="#ff7f0e", lw=1.2, label="corner network")
        ax.set_title("%s (p %.1f GeV, y0 %.0f mm, ty0 %.3f): x correction vs a shift of y0" % (lab, p[i], s[i, 1], s[i, 3]), fontsize=9)
        ax.set_xlabel("shift of y0 (mm)")
        ax.set_ylabel("x correction (um)")
        ax.legend(fontsize=8)
        ax = axes[row, 1]
        g = np.gradient(tgt, d)
        ax.plot(d, g, "k", lw=1.2, label="d target / d y0")
        ax.plot(d, np.gradient(mn, d), color="#1f77b4", lw=1.0, label="main network")
        ax.plot(d, np.gradient(cn, d), color="#ff7f0e", lw=1.0, label="corner network")
        ax.set_xlabel("shift of y0 (mm)")
        ax.set_ylabel("slope (um per mm)")
        ax.legend(fontsize=8)
        rough = np.std(np.diff(g))
        lines.append("  scan of %s (track %d): target range %.0f um over 60 mm; slope range %.1f um/mm; roughness (std of the change"
                     " of the slope a 0.1 mm step) %.3g; main net error rms %.1f um, corner net %.1f um" % (
                         lab, i, np.ptp(tgt), np.ptp(g), rough, np.sqrt(np.mean((mn - tgt) ** 2)), np.sqrt(np.mean((cn - tgt) ** 2))))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "edge_scan_y0.png"), dpi=120)
    plt.close(fig)

    # 3. the error by |y at 5 m|
    edges = np.array([0, 300, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1400])
    mid = 0.5 * (edges[1:] + edges[:-1])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    labels = dict(main="main network", corner="main + corner network above 700", tailw="tail-weighted network",
                  nystrom48="48 plain steps", arkn="ARKN", nystrom12="12 plain steps")
    for name in ("nystrom12", "main", "tailw", "nystrom48", "arkn"):
        r = err[name]
        if name == "main":
            pass
        med = [np.median(r[(np.abs(yy) >= a) & (np.abs(yy) < b)]) for a, b in zip(edges[:-1], edges[1:])]
        p99 = [np.percentile(r[(np.abs(yy) >= a) & (np.abs(yy) < b)], 99) for a, b in zip(edges[:-1], edges[1:])]
        axes[0].semilogy(mid, med, "o-", label=labels[name])
        axes[1].semilogy(mid, p99, "o-", label=labels[name])
    rc = np.where(np.abs(yy) > 700, err["corner"], err["main"])
    axes[0].semilogy(mid, [np.median(rc[(np.abs(yy) >= a) & (np.abs(yy) < b)]) for a, b in zip(edges[:-1], edges[1:])], "s--", label=labels["corner"])
    axes[1].semilogy(mid, [np.percentile(rc[(np.abs(yy) >= a) & (np.abs(yy) < b)], 99) for a, b in zip(edges[:-1], edges[1:])], "s--", label=labels["corner"])
    for ax, lab in zip(axes, ("median", "99 %")):
        ax.set_xlabel("|y| of the straight line at z = 5 m (mm)")
        ax.set_ylabel("radial end-point error, %s (um)" % lab)
        ax.grid(alpha=0.3)
        ax.axvline(700, color="r", ls="--", lw=0.8)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "edge_error_by_y5.png"), dpi=130)
    plt.close(fig)

    text = "\n".join(lines)
    open(os.path.join(RES, "edge_cases.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
