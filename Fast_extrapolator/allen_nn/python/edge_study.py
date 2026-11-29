"""The edge cases of the magnet crossing (12 Nystrom steps + network K=12 2x64, no ARKN fallback): where
they are, why the fixed steps fail there, and why training on them does not work. VALIDATION tracks only
(track set afc61a558211), except where the training set itself is the object (density, loss shares).

    python allen_nn/python/edge_study.py     -> figures/edge_cases/*.png, results/edge_study.txt,
                                                results/edge_clusters.csv, results/edge_worst1pc.csv
"""
from __future__ import annotations

import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_tools as an  # noqa: E402
import fallback_validation as fv  # noqa: E402
from tail_diagnosis import Field, planes_spec, radial  # noqa: E402

plt.rcParams.update({"font.size": 17, "axes.titlesize": 17, "axes.labelsize": 17, "legend.fontsize": 14,
                     "xtick.labelsize": 15, "ytick.labelsize": 15})
FIG = os.path.join(an.FOLDER, "figures", "edge_cases")
RES = os.path.join(an.FOLDER, "results")
NOFB = ":fallback=1e30"
W = lambda n: "tool:" + os.path.join(an.WEIGHTS, n + ".json") + NOFB  # noqa: E731
K = 12
PLANES = an.Z0 + np.arange(K + 1) * (an.Z1 - an.Z0) / K
SIZE = (16.64, 5.6)  # 1664 x 560 px at 100 dpi
DPI = 100
STORE = "/data/bfys/gscriven/fast_extrapolator_store"
POLE = (3800, 4900, 950, 1800)  # z from, z to, y from, y to (mm): the upper-pole region of the map


def at_z(s, z):
    return s[:, 0] + s[:, 2] * (z - an.Z0), s[:, 1] + s[:, 3] * (z - an.Z0)


def paths(s, zs):
    out, cur, z = [s.copy()], s.copy(), zs[0]
    for zn in zs[1:]:
        cur, _, _ = an.run("reference:100", cur, z, zn, precision="double")
        out.append(cur)
        z = zn
    return np.stack(out, 1)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=DPI)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    s, ref, p = fv.validation_tracks()
    n = len(s)
    field = Field()
    L = []
    err, ends = {}, {}
    for name, spec in (("tool", W("linear_nystrom_12_2x64")), ("nystrom12", "nystrom:12"), ("nystrom48", "nystrom:48"),
                       ("cornernet", W("stage3_corner_12_2x64")), ("arkn", "arkn")):
        e, _, c = an.run(spec, s, an.Z0, an.Z1)
        err[name], ends[name] = radial(e, ref), e
    x5, y5 = at_z(s, 5000)
    err["rule48"] = np.where(np.abs(y5) > 700, err["nystrom48"], err["tool"])
    err["corner"] = np.where(np.abs(y5) > 700, err["cornernet"], err["tool"])
    t = err["tool"]
    # the network part: the error the tool would have with the exact 12-step start (it has it) is
    # tool - nystrom12 = the network's correction; here: how much of the 12-step error the network removes
    net_corr = radial(ends["tool"], ends["nystrom12"])

    # ---------------- 1. clusters of the worst 1 %
    cut = np.percentile(t, 99)
    worst = t >= cut
    q = np.sign(s[:, 4])
    clusters = [
        ("upper corner (y at 5 m > 700 mm)", y5 > 700),
        ("lower corner (y at 5 m < -700 mm)", y5 < -700),
        ("low p < 3 GeV, |y at 5 m| <= 700", (np.abs(y5) <= 700) & (p < 3)),
        ("other", (np.abs(y5) <= 700) & (p >= 3)),
    ]
    L.append("Validation tracks: %d. Worst 1 %% of the tool (no fallback): %d tracks, error >= %.0f um." % (n, worst.sum(), cut))
    rows = []
    for name, m in clusters:
        w = m & worst
        row = dict(cluster=name, tracks_in_region=int(m.sum()), share_of_region=m.mean(), worst1pc=int(w.sum()),
                   share_of_worst1pc=w.sum() / worst.sum())
        for k in ("tool", "nystrom12", "nystrom48", "corner", "arkn"):
            row[k + "_median_region"] = float(np.median(err[k][m])) if m.any() else np.nan
            row[k + "_p99_region"] = float(np.percentile(err[k][m], 99)) if m.sum() > 10 else np.nan
            row[k + "_median_worst"] = float(np.median(err[k][w])) if w.any() else np.nan
        row["p_gev_worst_min_median_max"] = "%.1f / %.1f / %.1f" % (p[w].min(), np.median(p[w]), p[w].max()) if w.any() else "-"
        row["charge_plus_worst"] = int((q[w] > 0).sum())
        row["network_removed_share_worst"] = float(np.median(1 - t[w] / np.maximum(err["nystrom12"][w], 1e-9))) if w.any() else np.nan
        rows.append(row)
    with open(os.path.join(RES, "edge_clusters.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    L.append("| cluster | tracks | worst 1 % | tool med / 99 % | 12 steps med / 99 % | 48 steps med / 99 % | corner net med / 99 % | ARKN med / 99 % | p of worst (min/med/max) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append("| %s | %d (%.1f %%) | %d (%.0f %%) | %.1f / %.0f | %.1f / %.0f | %.1f / %.0f | %.1f / %.0f | %.1f / %.0f | %s |" % (
            r["cluster"], r["tracks_in_region"], 100 * r["share_of_region"], r["worst1pc"], 100 * r["share_of_worst1pc"],
            r["tool_median_region"], r["tool_p99_region"], r["nystrom12_median_region"], r["nystrom12_p99_region"],
            r["nystrom48_median_region"], r["nystrom48_p99_region"], r["corner_median_region"], r["corner_p99_region"],
            r["arkn_median_region"], r["arkn_p99_region"], r["p_gev_worst_min_median_max"]))
    np.savetxt(os.path.join(RES, "edge_worst1pc.csv"),
               np.column_stack([np.where(worst)[0], p[worst], s[worst], x5[worst], y5[worst], t[worst], err["nystrom12"][worst],
                                err["nystrom48"][worst], err["cornernet"][worst], err["arkn"][worst]]),
               delimiter=",", fmt="%.6g", comments="",
               header="track,p_gev,x0,y0,tx0,ty0,qop_c,x_at_5m,y_at_5m,tool_um,nystrom12_um,nystrom48_um,corner_net_um,arkn_um")
    # the hot cells of the 99 % map, and other checks
    for lab, mx, mt in (("x0 ~ -300 mm, tx0 ~ -0.12", np.abs(s[:, 0] + 300) < 75, np.abs(s[:, 2] + 0.12) < 0.03),
                        ("x0 ~ 0 mm, tx0 ~ +0.05", np.abs(s[:, 0]) < 75, np.abs(s[:, 2] - 0.05) < 0.03)):
        m = mx & mt
        L.append("hot cell %s: %d tracks, %d above 200 um, of which with |y at 5 m| > 700: %d; the rest: max error %.0f um" % (
            lab, m.sum(), (m & (t > 200)).sum(), (m & (t > 200) & (np.abs(y5) > 700)).sum(),
            t[m & (np.abs(y5) <= 700)].max() if (m & (np.abs(y5) <= 700)).any() else 0))
    dom = json.load(open(os.path.join(an.WEIGHTS, "linear_nystrom_12_2x64.json")))["domain"]
    out_box = (np.abs(s[:, 0]) > dom["most_abs_x"]) | (np.abs(s[:, 1]) > dom["most_abs_y"]) | (np.abs(s[:, 2]) > dom["most_abs_tx"]) | \
        (np.abs(s[:, 3]) > dom["most_abs_ty"]) | (np.abs(s[:, 4]) > dom["most_abs_qop"])
    L.append("outside the training box: %d validation tracks" % out_box.sum())
    up8, dn8 = y5 > 800, y5 < -800
    L.append("y at 5 m > 800: %d tracks, %d above 200 um; < -800: %d tracks, %d above 200 um" % (
        up8.sum(), (up8 & (t > 200)).sum(), dn8.sum(), (dn8 & (t > 200)).sum()))
    L.append("charge in the worst 1 %%: %d positive, %d negative" % ((q[worst] > 0).sum(), (q[worst] < 0).sum()))

    # paths of the worst 50 and 50 core tracks, finely
    zs = np.linspace(an.Z0, an.Z1, 105)
    iw = np.argsort(t)[::-1][:50]
    ic = np.where((np.abs(y5) < 500) & (t < 5))[0][:40]
    pw, pc = paths(s[iw], zs), paths(s[ic], zs)
    L.append("worst-50 paths: largest |x| %.0f mm, largest |y| %.0f mm on the way (the map grid spans +-4000 mm)" % (
        np.abs(pw[:, :, 0]).max(), np.abs(pw[:, :, 1]).max()))
    xw_mid = float(np.median(pw[:, 40, 0]))

    # ---------------- 2a. the field in z-y and z-x with the worst paths
    zg = np.linspace(2000, 8500, 261)
    for what, fname in (("B", "a1_paths_zy_absB.png"), ("dBy", "a2_paths_zy_dBydz.png")):
        yg = np.linspace(-1900, 1900, 191)
        Z, Y = np.meshgrid(zg, yg)
        Bv = field(np.full(Z.size, xw_mid), Y.ravel(), Z.ravel()).reshape(Z.shape + (3,))
        fig, ax = plt.subplots(figsize=SIZE)
        if what == "B":
            im = ax.pcolormesh(Z, Y, np.linalg.norm(Bv, axis=-1), cmap="magma", vmin=0, vmax=2.5, shading="auto")
            lab = "|B| (T)"
        else:
            im = ax.pcolormesh(Z, Y, np.gradient(Bv[..., 1], zg, axis=1) * 1e3, cmap="RdBu_r", vmin=-8, vmax=8, shading="auto")
            lab = "dBy/dz (T/m)"
        for k in range(len(pc)):
            ax.plot(zs, pc[k, :, 1], color="#6fc8ff", lw=0.8, alpha=0.6)
        for k in range(len(pw)):
            ax.plot(zs, pw[k, :, 1], color="#7CFC00", lw=1.2)
        for zp in PLANES:
            ax.axvline(zp, color="w" if what == "B" else "0.4", lw=0.8, alpha=0.7)
        ax.add_patch(Rectangle((POLE[0], POLE[2]), POLE[1] - POLE[0], POLE[3] - POLE[2], fill=False, ec="cyan", lw=2.5, ls="--"))
        ax.set_xlim(2000, 8500)
        ax.set_ylim(-1900, 1900)
        ax.set_xlabel("z (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title("%s at x = %.0f mm. Green: the 50 worst tracks; blue: 40 core tracks; lines: the 12 step planes; dashed: the upper pole" % (
            lab.split(" ")[0], xw_mid), fontsize=14)
        fig.colorbar(im, ax=ax, label=lab, pad=0.01)
        fig.tight_layout()
        save(fig, fname)
    xg = np.linspace(-1500, 1500, 151)
    Z, X = np.meshgrid(zg, xg)
    yw_mid = 1100.0
    Bv = field(X.ravel(), np.full(X.size, yw_mid), Z.ravel()).reshape(Z.shape + (3,))
    fig, ax = plt.subplots(figsize=SIZE)
    im = ax.pcolormesh(Z, X, np.linalg.norm(Bv, axis=-1), cmap="magma", vmin=0, vmax=2.5, shading="auto")
    for k in range(len(pw)):
        ax.plot(zs, pw[k, :, 0], color="#7CFC00", lw=1.2)
    for zp in PLANES:
        ax.axvline(zp, color="w", lw=0.8, alpha=0.7)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("x (mm)")
    ax.set_title("|B| at y = %.0f mm (the height of the worst tracks at the pole), with the 50 worst tracks in z-x" % yw_mid, fontsize=14)
    fig.colorbar(im, ax=ax, label="|B| (T)", pad=0.01)
    fig.tight_layout()
    save(fig, "a3_paths_zx_absB.png")

    # ---------------- 2a'. why y > 0: the field across y, mirrored, at the x of the worst tracks
    ys = np.linspace(0, 1600, 321)
    fig, axes = plt.subplots(1, 3, figsize=SIZE, sharey=True)
    for ax, zv in zip(axes, (3900, 4200, 4500)):
        for sign, col, lab in ((1, "#d62728", "y > 0 (up)"), (-1, "#1f77b4", "y < 0 (down), mirrored")):
            Bv = field(np.full_like(ys, -330.0), sign * ys, np.full_like(ys, float(zv)))
            ax.plot(ys, np.linalg.norm(Bv, axis=1), color=col, lw=2, label=lab)
        ax.axvspan(900, 1400, color="0.92", zorder=-1)
        ax.set_title("|B| at z = %d mm, x = -330 mm" % zv, fontsize=14)
        ax.set_xlabel("|y| (mm)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("|B| (T)")
    axes[0].legend()
    fig.tight_layout()
    save(fig, "a4_field_up_vs_down.png")
    for zv in (3900, 4200, 4500):
        for yv in (1000, 1200):
            bu = np.linalg.norm(field(np.array([-330.0]), np.array([float(yv)]), np.array([float(zv)]))[0])
            bd = np.linalg.norm(field(np.array([-330.0]), np.array([-float(yv)]), np.array([float(zv)]))[0])
            L.append("|B| at x = -330, z = %d, |y| = %d: up %.2f T, down %.2f T" % (zv, yv, bu, bd))

    # ---------------- 2b. error over (x, y) at z = 5 m and at the end plane
    fig, axes = plt.subplots(1, 2, figsize=SIZE)
    o = np.argsort(t)
    for ax, (xx, yy, lab) in zip(axes, ((x5, y5, "straight line at z = 5 m"), (ref[:, 0], ref[:, 1], "reference end, z = 7826 mm"))):
        sc = ax.scatter(xx[o], yy[o], c=np.clip(t[o], 1, 3e4), s=3, cmap="viridis", norm=LogNorm(1, 3e4))
        if "5 m" in lab:
            ax.add_patch(Rectangle((-2200, 700), 4400, 1000, fill=False, ec="r", lw=2, ls="--"))
            ax.add_patch(Rectangle((-2200, -1700), 4400, 1000, fill=False, ec="orange", lw=2, ls="--"))
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(lab)
    fig.colorbar(sc, ax=axes, label="tool error (um)", pad=0.01)
    save(fig, "b_error_xy.png")

    # ---------------- 2c. one figure per cluster: where, and the error against the ARKN
    for ci, (name, m) in enumerate(clusters):
        fig, axes = plt.subplots(1, 2, figsize=SIZE, gridspec_kw=dict(width_ratios=[1, 1.4]))
        ax = axes[0]
        ax.scatter(x5, y5, s=1, color="0.8")
        ax.scatter(x5[m], y5[m], s=3, color="#1f77b4", label="cluster")
        ax.scatter(x5[m & worst], y5[m & worst], s=12, color="r", label="in the worst 1 %")
        ax.set_xlabel("x at 5 m (mm)")
        ax.set_ylabel("y at 5 m (mm)")
        ax.legend(loc="lower right", markerscale=3)
        ax.set_title("%s: %d tracks" % (name, m.sum()), fontsize=14)
        ax = axes[1]
        bins = np.logspace(-1, 4.7, 60)
        for k, col in (("tool", "#1f77b4"), ("nystrom12", "0.5"), ("rule48", "#2ca02c"), ("arkn", "#d62728")):
            lab = dict(tool="tool (network)", nystrom12="12 plain steps", rule48="tool + 48-step rule", arkn="ARKN")[k]
            ax.hist(err[k][m], bins=bins, histtype="step", lw=2, color=col, label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("radial end-point error (um)")
        ax.set_ylabel("tracks")
        ax.legend()
        fig.tight_layout()
        save(fig, "c%d_cluster_%s.png" % (ci + 1, name.split(" (")[0].split(",")[0].replace(" ", "_").replace("<", "lt")))

    # ---------------- 2d. training density against failing density
    tr = np.fromfile(os.path.join(fv.SPLITS, "training", "start_state.f64")).reshape(-1, 5)
    tx5, ty5 = at_z(tr, 5000)
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True)
    xb, yb = np.linspace(-2200, 2200, 45), np.linspace(-1600, 1600, 33)
    h0 = axes[0].hist2d(tx5, ty5, bins=[xb, yb], norm=LogNorm(1, 3e3), cmap="Blues")
    axes[0].set_title("training tracks (108,915)")
    h1 = axes[1].hist2d(x5[t > 200], y5[t > 200], bins=[xb, yb], norm=LogNorm(1, 30), cmap="Reds")
    axes[1].set_title("validation tracks with tool error > 200 um (%d)" % (t > 200).sum())
    for ax in axes:
        ax.set_xlabel("x at 5 m (mm)")
    axes[0].set_ylabel("y at 5 m (mm)")
    fig.colorbar(h0[3], ax=axes[0], label="tracks a cell", pad=0.01)
    fig.colorbar(h1[3], ax=axes[1], label="tracks a cell", pad=0.01)
    fig.tight_layout()
    save(fig, "d_density_training_vs_failing.png")
    for lo in (600, 800, 1000):
        L.append("training tracks with y at 5 m > %d: %d (%.2f %%); validation failing (> 200 um) there: %d of %d" % (
            lo, (ty5 > lo).sum(), 100 * (ty5 > lo).mean(), ((y5 > lo) & (t > 200)).sum(), (y5 > lo).sum()))

    # ---------------- 2e. the two worst tracks: local step error and the field against the 3 reads a step
    order = np.argsort(t)[::-1]
    for rank in (0, 1):
        i = int(order[rank])
        refk = [s[i:i + 1]]
        for k in range(1, K + 1):
            e, _, _ = an.run("reference:2000", refk[-1], PLANES[k - 1], PLANES[k], precision="double")
            refk.append(e)
        local = []
        for k in range(1, K + 1):
            one, _, _ = an.run(planes_spec(PLANES[k - 1:k + 1]), refk[k - 1], an.Z0, an.Z1)
            local.append(radial(one, refk[k])[0])
        # the field along the 12-step path, finely, and the reads of the steps (start, middle, end)
        st = [s[i:i + 1]]
        for k in range(1, K + 1):
            e, _, _ = an.run(planes_spec(PLANES[k - 1:k + 1]), st[-1], an.Z0, an.Z1)
            st.append(e)
        zf = np.linspace(an.Z0, an.Z1, 2000)
        pf = paths(s[i:i + 1], np.linspace(an.Z0, an.Z1, 400))[0]
        xf, yf = np.interp(zf, np.linspace(an.Z0, an.Z1, 400), pf[:, 0]), np.interp(zf, np.linspace(an.Z0, an.Z1, 400), pf[:, 1])
        Bf = field(xf, yf, zf)
        reads_z, reads_B = [], []
        for k in range(K):
            a, b = st[k][0], st[k + 1][0]
            for frac in (0.0, 0.5, 1.0):
                z = PLANES[k] + frac * (PLANES[k + 1] - PLANES[k])
                # the Nystrom middle read is at the half-step position predicted from the step start
                xr = a[0] + frac * (b[0] - a[0])
                yr = a[1] + frac * (b[1] - a[1])
                reads_z.append(z)
                reads_B.append(field(np.array([xr]), np.array([yr]), np.array([z]))[0])
        reads_B = np.array(reads_B)
        fig, axes = plt.subplots(1, 2, figsize=SIZE, gridspec_kw=dict(width_ratios=[1, 1.8]))
        ax = axes[0]
        ax.bar(np.arange(1, K + 1), local, color=["#d62728" if v == max(local) else "#1f77b4" for v in local])
        ax.set_yscale("log")
        ax.set_xlabel("step (z %.0f -> %.0f mm)" % (an.Z0, an.Z1))
        ax.set_ylabel("local error of the step (um)")
        ax.set_title("track %d: p %.1f GeV, error %.1f mm" % (i, p[i], t[i] / 1e3), fontsize=14)
        ax = axes[1]
        ax.plot(zf, Bf[:, 1], color="k", lw=1.5, label="By along the true path")
        ax.plot(zf, Bf[:, 2], color="0.6", lw=1.2, label="Bz along the true path")
        ax.plot(reads_z, reads_B[:, 1], "o", color="#d62728", ms=7, label="By at the 3 reads a step")
        for zp in PLANES:
            ax.axvline(zp, color="0.8", lw=0.8)
        ax.set_xlabel("z (mm)")
        ax.set_ylabel("field (T)")
        ax.legend(loc="upper right")
        ax.set_title("the field the track sees, and what 12 steps read of it", fontsize=14)
        fig.tight_layout()
        save(fig, "e%d_worst_track_steps_and_field.png" % (rank + 1))
        L.append("worst track %d (rank %d): p %.1f GeV, start %s, tool %.0f um, 12 steps %.0f um, 48 steps %.0f um, ARKN %.0f um;"
                 " local error by step (um) %s; largest By on the path %.2f T at z %.0f mm" % (
                     i, rank + 1, p[i], np.round(s[i], 3).tolist(), t[i], err["nystrom12"][i], err["nystrom48"][i], err["arkn"][i],
                     np.round(local, 0).tolist(), Bf[:, 1].max(), zf[np.argmax(Bf[:, 1])]))

    # ---------------- 3a. the target against y0 and ty0, core and edge; which part has the kinks
    def scan(i, comp, half, num=801):
        d = np.linspace(-half, half, num)
        ss = np.repeat(s[i:i + 1], num, 0)
        ss[:, comp] += d
        r_, _, _ = an.run("reference:4000", ss, an.Z0, an.Z1, precision="double")
        st_, _, _ = an.run("nystrom:12", ss, an.Z0, an.Z1, precision="double")
        m_, _, _ = an.run(W("linear_nystrom_12_2x64"), ss, an.Z0, an.Z1)
        c_, _, _ = an.run(W("stage3_corner_12_2x64"), ss, an.Z0, an.Z1)
        return d, r_[:, 0] * 1e3, st_[:, 0] * 1e3, m_[:, 0] * 1e3, c_[:, 0] * 1e3

    i_edge, i_core = int(order[0]), int(np.where((np.abs(y5) < 300) & (t < 3) & (p > 3) & (p < 10))[0][0])
    kink_rows = []
    for comp, half, unit, fname in ((1, 30.0, "mm", "f1_target_scan_y0.png"), (3, 0.01, "rad", "f2_target_scan_ty0.png")):
        fig, axes = plt.subplots(1, 3, figsize=SIZE)
        for i, lab, col in ((i_core, "core", "#1f77b4"), (i_edge, "edge", "#d62728")):
            d, r_, st_, m_, c_ = scan(i, comp, half)
            tgt = r_ - st_
            g_r, g_s = np.gradient(r_, d), np.gradient(st_, d)
            jr, js = np.abs(np.diff(g_r)), np.abs(np.diff(g_s))
            thr = 0.02 * max(np.ptp(g_r), 1e-12)
            kink_rows.append(({1: "y0", 3: "ty0"}[comp], lab, i, p[i], np.ptp(tgt), np.ptp(g_r), (jr > thr).sum(), jr.max(), (js > thr).sum(), js.max(),
                              np.sqrt(np.mean((m_ - r_) ** 2)), np.sqrt(np.mean((c_ - r_) ** 2))))
            axes[0].plot(d, tgt - tgt.mean(), color=col, lw=2, label="%s track (%.1f GeV)" % (lab, p[i]))
            axes[1].plot(d, g_r / np.abs(g_r).max(), color=col, lw=2, label="%s: reference end" % lab)
            axes[2].plot(d, g_s / np.abs(g_s).max(), color=col, lw=2, label="%s: 12 steps" % lab)
        axes[0].set_title("target (reference - 12 steps), x, minus its mean", fontsize=14)
        axes[0].set_ylabel("um")
        axes[1].set_title("d(reference end x)/d%s, scaled" % {1: "y0", 3: "ty0"}[comp], fontsize=14)
        axes[2].set_title("d(12-step end x)/d%s, scaled" % {1: "y0", 3: "ty0"}[comp], fontsize=14)
        for ax in axes:
            ax.set_xlabel("shift of %s (%s)" % ({1: "y0", 3: "ty0"}[comp], unit))
            ax.legend(fontsize=12)
        fig.tight_layout()
        save(fig, fname)
    L.append("\nScans (801 points; a kink = a jump of the slope by more than 2 % of its range between two points):")
    L.append("| scan | track | p (GeV) | target range (um) | slope range of reference end (um/unit) | kinks: reference | largest jump: reference | kinks: 12 steps | largest jump: 12 steps | main net rms vs reference (um) | corner net rms (um) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in kink_rows:
        L.append("| %s | %s (%d) | %.1f | %.0f | %.3g | %d | %.3g | %d | %.3g | %.1f | %.1f |" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11]))

    # ---------------- 3b. the scaled target, core against corner
    cst = json.load(open(os.path.join(STORE, "runs", "linear_nystrom_12_2x64", "constants.json")))
    so, sq = np.array(cst["scale_of_outputs"]), cst["scale_of_qop"]
    start12 = ends["nystrom12"][:, :4]
    u = (ref[:, :4] - start12) / (so * (s[:, 4:5] / sq))
    ua = np.abs(u)
    corner = np.abs(y5) > 700
    L.append("\nThe target in the network's units, u = (reference end - 12 steps) / (sigma_out * (q/p) / sigma_qp), sigma_out = %s:" % np.round(so, 9).tolist())
    L.append("| tracks | x: median / 99 % / largest | y | tx | ty |")
    L.append("|---|---|---|---|---|")
    for lab, m in (("core (|y at 5 m| <= 700)", ~corner), ("corner (|y at 5 m| > 700)", corner)):
        L.append("| %s | %s |" % (lab, " | ".join("%.2g / %.3g / %.3g" % (np.median(ua[m, c]), np.percentile(ua[m, c], 99), ua[m, c].max()) for c in range(4))))
    fig, axes = plt.subplots(1, 2, figsize=SIZE)
    bins = np.logspace(-3, 4, 80)
    for ax, c, lab in ((axes[0], 0, "x"), (axes[1], 3, "ty")):
        ax.hist(ua[~corner, c], bins=bins, histtype="step", lw=2, density=True, label="core")
        ax.hist(ua[corner, c], bins=bins, histtype="step", lw=2, density=True, label="corner")
        ax.axvspan(1e-3, 3, color="0.9", zorder=-1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("|target| in network units, %s (grey: |u| < 3)" % lab)
        ax.set_ylabel("density")
        ax.legend()
    fig.tight_layout()
    save(fig, "g_scaled_target.png")

    # ---------------- 3c. the pseudo-Huber loss: who carries the gradient (main network on the training tracks)
    trr = np.fromfile(os.path.join(fv.SPLITS, "training", "reference_end_state.f64")).reshape(-1, 5)[:, :4]
    et, _, _ = an.run(W("linear_nystrom_12_2x64"), tr, an.Z0, an.Z1)
    e = et[:, :4] - trr
    delta = np.maximum(np.median(np.abs(e), axis=0), np.array([2e-3, 2e-3, 1e-6, 1e-6]))
    r = e / delta
    # d loss / d (network output), per track and component: (r / sqrt(1 + r^2)) / delta * sigma_out * (q/p) / sigma_qp
    gmag = np.abs(r / np.sqrt(1 + r * r)) / delta * so * np.abs(tr[:, 4:5]) / sq
    gsum = gmag.sum(axis=1)
    tc = np.abs(ty5) > 700
    L.append("\nPseudo-Huber gradient on the 108,915 training tracks (main network at its best round): delta = median |error| = %s" % np.round(delta, 7).tolist())
    L.append("  corner tracks (|y at 5 m| > 700): %.1f %% of the tracks, %.1f %% of the loss gradient; the cap of the gradient a track is 1/delta" % (
        100 * tc.mean(), 100 * gsum[tc].sum() / gsum.sum()))
    w = 1 + 19 * np.clip((np.abs(ty5) - 500) / 400, 0, 1)
    L.append("  with the tail weight (1 -> 20 from 500 to 900 mm): corner share %.1f %%; tracks with |y at 5 m| > 500 take %.1f %%" % (
        100 * (w * gsum)[tc].sum() / (w * gsum).sum(), 100 * (w * gsum)[np.abs(ty5) > 500].sum() / (w * gsum).sum()))
    L.append("  share of corner residuals beyond 10 delta (in the flat part of the loss): x %.1f %%, ty %.1f %%" % (
        100 * (np.abs(r[tc, 0]) > 10).mean(), 100 * (np.abs(r[tc, 3]) > 10).mean()))

    # ---------------- 3d. the made corner tracks: new information or near-copies?
    D = os.path.join(STORE, "stage_3_corner", "data", "corner_training")
    cs = np.fromfile(os.path.join(D, "start_state.f64")).reshape(-1, 5)
    meta = json.load(open(os.path.join(STORE, "stage_3_corner", "data", "meta.json")))
    nreal = meta["corner_training"]["real"]
    real, made = cs[:nreal], cs[nreal:]
    sd = real.std(axis=0)
    rng = np.random.default_rng(1)

    def nn_dist(a, b, same=False):
        out = np.empty(len(a))
        for k0 in range(0, len(a), 500):
            d2 = (((a[k0:k0 + 500, None, :] - b[None, :, :]) / sd) ** 2).sum(-1)
            if same:
                d2[np.arange(d2.shape[0]), np.arange(k0, k0 + d2.shape[0])] = np.inf
            out[k0:k0 + 500] = np.sqrt(d2.min(1))
        return out
    sub_real = real[rng.choice(len(real), 3000, replace=False)]
    d_rr = nn_dist(sub_real, sub_real, same=True)
    d_mr = nn_dist(made[rng.choice(len(made), 3000, replace=False)], real)
    L.append("\nMade corner tracks (jitter 0.05 x spread): nearest real track, in units of the spread of each start component:")
    L.append("  real -> nearest other real (3,000 sampled): median %.3f, 90 %% %.3f; made -> nearest real: median %.3f, 90 %% %.3f" % (
        np.median(d_rr), np.percentile(d_rr, 90), np.median(d_mr), np.percentile(d_mr, 90)))
    L.append("  spread of y0 in the corner set: %.0f mm, so the jitter in y0 is %.1f mm; the kinks of the 12-step end in y0 are ~10 mm apart (scan)" % (
        sd[1], 0.05 * sd[1]))

    # ---------------- 3f. learning curves of the four stage-3 runs
    fig, axes = plt.subplots(1, 2, figsize=SIZE)
    for name, col in (("corner_12_2x64", "#d62728"), ("corner_12_2x32", "#ff9896"), ("tailw_12_2x64", "#1f77b4"), ("tailw_12_2x32", "#aec7e8")):
        rows_ = list(csv.DictReader(open(os.path.join(STORE, "stage_3_corner", "runs", name, "rounds.csv"))))
        rr = np.array([int(r_["round"]) for r_ in rows_])
        axes[0].semilogy(rr, [float(r_["loss_last"]) for r_ in rows_], color=col, lw=2, label=name)
        axes[1].semilogy(rr, [float(r_["validation_above_700_p99"]) for r_ in rows_], color=col, lw=2, label=name)
        st = json.load(open(os.path.join(STORE, "stage_3_corner", "runs", name, "state.json")))
        b = int(np.argmin(st["scores"]))
        L.append("learning curve %s: %d rounds, ended %s, best round %d; training loss first %.3g, best-round %.3g, last %.3g; validation corner 99 %% at round 1 %.0f um, best round %.0f, last %.0f" % (
            name, len(rows_), st["ended"], b + 1, float(rows_[0]["loss_last"]), float(rows_[b]["loss_last"]), float(rows_[-1]["loss_last"]),
            float(rows_[0]["validation_above_700_p99"]), float(rows_[b]["validation_above_700_p99"]), float(rows_[-1]["validation_above_700_p99"])))
    axes[0].set_xlabel("round")
    axes[0].set_ylabel("training loss (pseudo-Huber), end of round")
    axes[1].set_xlabel("round")
    axes[1].set_ylabel("validation, |y at 5 m| > 700: 99 % (um)")
    axes[0].legend(fontsize=12)
    fig.tight_layout()
    save(fig, "h_learning_curves.png")

    text = "\n".join(L)
    open(os.path.join(RES, "edge_study.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
