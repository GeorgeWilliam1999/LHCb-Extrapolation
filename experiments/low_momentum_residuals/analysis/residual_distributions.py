"""Full endpoint residual distributions, below 3 GeV and over the whole phase space.

Input: a folder of per-track files, one .npz per model, written by dump_per_track.py.
Each file holds:
    name      model label (str)
    group     "network" or "no network" (str)
    z0_mm     z of the start plane (float)
    start     (n, 5) start state x, y [mm], tx, ty, q/p
    p_gev     (n,) momentum
    pred_end  (n, 4) model end state x, y [mm], tx, ty
    ref_end   (n, 4) RK6 end state on the same map
All files must hold the same test tracks in the same order (checked).

Residual = model - reference. x and y in micrometres, slopes in microradians.
Radial error = distance of the two end positions in micrometres.
Tail = the worst 5 % of all test tracks by radial error, per model.

    python residual_distributions.py <per_track_folder> <out_folder>
Writes figures/*.png and tables/*.csv into <out_folder>. Reads nothing else.
"""
import csv
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Z_MID_MM = 5000.0
Q = (0.50, 0.68, 0.90, 0.95, 0.99)
COARSE = [(0, 3), (3, 5), (5, 8), (8, 20), (20, 50), (50, np.inf)]
FINE = list(zip(np.r_[np.arange(1.5, 3.0, 0.25), 3, 4, 5, 6.5, 8, 12, 20, 35, 50],
                np.r_[np.arange(1.75, 3.01, 0.25), 4, 5, 6.5, 8, 12, 20, 35, 50, np.inf]))
COMP = (("x", "x [um]"), ("y", "y [um]"), ("tx", "tx [urad]"), ("ty", "ty [urad]"))
TAIL = 0.95
# one fixed tab20 colour per model (no two equal); networks solid, no-network dashed
TAB20 = plt.get_cmap("tab20").colors
COLOUR = {
    "Network 1: chained correction, 64 steps x 2 stages": TAB20[0],
    "Network 1: chained correction, 256 steps x 2 stages": TAB20[1],
    "Network 2: straight line + one call, 2x64": TAB20[2],
    "Network 2: straight line + one call, 2x128": TAB20[3],
    "Network 3: 4 Nystrom steps + one call, 2x64": TAB20[5],
    "Network 3: 8 Nystrom steps + one call, 2x64": TAB20[4],
    "Network 3: 12 Nystrom steps + one call, 2x64": TAB20[6],
    "Network 4: label-free path network, alone": TAB20[8],
    "Fixed Nystrom, 12 steps": TAB20[9],
    "Fixed Nystrom, 19 steps": TAB20[18],
    "Straight line + degree-9 polynomial": TAB20[10],
    "LHCb adaptive Nystrom, tolerance 5 um": TAB20[14],
    "HLT1 parametrised step": TAB20[12],
}
REGION_A = "|y| at 5 m > 600 mm or |ty0| > 0.2"
SPLIT_MODELS = ("Network 1: chained correction, 64 steps x 2 stages", "Network 3: 12 Nystrom steps + one call, 2x64",
                "Fixed Nystrom, 19 steps", "Straight line + degree-9 polynomial", "LHCb adaptive Nystrom, tolerance 5 um")


def style(m):
    return dict(color=COLOUR[m["name"]], ls="-" if m["group"] == "network" else "--")


def load(folder):
    models = []
    for f in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        d = np.load(f, allow_pickle=False)
        m = {k: d[k] for k in d.files}
        m["name"], m["group"] = str(m["name"]), str(m["group"])
        r = m["pred_end"] - m["ref_end"]
        m["res"] = {"x": r[:, 0] * 1e3, "y": r[:, 1] * 1e3, "tx": r[:, 2] * 1e6, "ty": r[:, 3] * 1e6}
        m["radial"] = np.hypot(r[:, 0], r[:, 1]) * 1e3
        models.append(m)
    base = models[0]
    for m in models[1:]:
        assert np.array_equal(m["start"], base["start"]), "different tracks: %s" % m["name"]
    return models


def features(m):
    s, z0 = m["start"], float(m["z0_mm"])
    return {
        "p [GeV]": m["p_gev"],
        "tx0": s[:, 2], "ty0": s[:, 3],
        "x at 5 m [mm]": s[:, 0] + s[:, 2] * (Z_MID_MM - z0),
        "y at 5 m [mm]": s[:, 1] + s[:, 3] * (Z_MID_MM - z0),
        "charge": np.sign(s[:, 4]),
    }


def qrow(v):
    if v.size == 0:
        return [0] + [np.nan] * (len(Q) + 2)
    return [v.size] + list(np.quantile(v, Q)) + [v.max(), v.mean()]


def tables(models, out):
    head = ["model", "group", "band_GeV", "quantity", "n"] + ["q%02d" % round(100 * q) for q in Q] + ["max", "mean"]
    with open(os.path.join(out, "tables", "quantiles_by_momentum.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for m in models:
            p = m["p_gev"]
            for name, bins in (("coarse", COARSE), ("fine", FINE)):
                for lo, hi in [(0, np.inf)] + bins:
                    k = (p >= lo) & (p < hi)
                    band = "%g-%g" % (lo, hi)
                    w.writerow([m["name"], m["group"], band, "radial_um"] + qrow(m["radial"][k]))
                    for c, _ in COMP:
                        w.writerow([m["name"], m["group"], band, "abs_" + c] + qrow(np.abs(m["res"][c][k])))
                        v = m["res"][c][k]
                        w.writerow([m["name"], m["group"], band, "signed_" + c, v.size]
                                   + list(np.quantile(v, (0.01, 0.16, 0.5, 0.84, 0.99))) + [np.nan, v.mean()])
    # signed rows reuse columns: q50..q99 hold the 1, 16, 50, 84, 99 % points (stated in README)


def fig_unbinned(models, out):
    for lowp, tag in ((True, "below_3GeV"), (False, "all_momenta")):
        fig, axes = plt.subplots(1, 4, figsize=(22, 5))
        for ax, (c, label) in zip(axes, COMP):
            allv = np.concatenate([m["res"][c][(m["p_gev"] < 3) if lowp else slice(None)] for m in models])
            lim = np.quantile(np.abs(allv), 0.999)
            lin = 10.0 ** np.floor(np.log10(np.quantile(np.abs(allv), 0.25) + 1e-12))
            edges = np.unique(np.r_[-np.geomspace(lin, lim, 40)[::-1], np.linspace(-lin, lin, 9), np.geomspace(lin, lim, 40)])
            for m in models:
                v = m["res"][c][(m["p_gev"] < 3) if lowp else slice(None)]
                ax.hist(np.clip(v, -lim, lim), bins=edges, histtype="step", lw=1.2, density=True,
                        label=m["name"], **style(m))
            ax.set_xscale("symlog", linthresh=lin)
            ax.set_yscale("log")
            ax.set_xlabel("model - RK6, " + label)
            ax.set_title(label)
        axes[0].set_ylabel("density per unit (bins of unequal width; ends clipped at the 99.9 % point)")
        axes[-1].legend(fontsize=7, loc="upper right")
        fig.suptitle("Signed end-state residual, %s, test split" % tag.replace("_", " "))
        fig.tight_layout()
        fig.savefig(os.path.join(out, "figures", "unbinned_signed_%s.png" % tag), dpi=130)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 6))
    for m in models:
        for lowp, ls in ((True, "-"), (False, ":")):
            v = np.sort(m["radial"][m["p_gev"] < 3] if lowp else m["radial"])
            ax.plot(v, 1 - np.arange(v.size) / v.size, ls=ls, lw=1.2, color=COLOUR[m["name"]],
                    label="%s, %s" % (m["name"], "< 3 GeV" if lowp else "all") )
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("radial end error [um]"); ax.set_ylabel("fraction of tracks above")
    ax.axhline(0.05, color="k", lw=0.6)
    ax.legend(fontsize=6, ncol=2)
    ax.set_title("Survival curve of the radial error (solid: below 3 GeV, dotted: all)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "unbinned_radial_survival.png"), dpi=130)
    plt.close(fig)


def fig_binned(models, out):
    centres = [(lo + (hi if np.isfinite(hi) else 80)) / 2 for lo, hi in FINE]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5), sharey=False)
    for ax, q in zip(axes, (0.5, 0.95, 0.99)):
        for m in models:
            p = m["p_gev"]
            y = [np.quantile(m["radial"][(p >= lo) & (p < hi)], q) if ((p >= lo) & (p < hi)).sum() > 20 else np.nan
                 for lo, hi in FINE]
            ax.plot(centres, y, marker="o", ms=3, label=m["name"], **style(m))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.axvline(3, color="k", lw=0.6)
        ax.set_xlabel("momentum [GeV]"); ax.set_ylabel("radial error [um]")
        ax.set_title("%d %% point per momentum bin" % round(100 * q))
    axes[-1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "binned_quantiles_vs_p.png"), dpi=130)
    plt.close(fig)


def maps(models, out):
    pairs = (("tx0", "ty0"), ("x at 5 m [mm]", "y at 5 m [mm]"), ("p [GeV]", "y at 5 m [mm]"))
    for m in models:
        F = features(m)
        cut = np.quantile(m["radial"], TAIL)
        tail = m["radial"] > cut
        fig, axes = plt.subplots(3, 3, figsize=(17, 14))
        for row, (a, b) in zip(axes, pairs):
            xa, xb = F[a], F[b]
            ea = np.quantile(xa, [0.002, 0.998]) if a != "p [GeV]" else np.log10([xa.min(), xa.max()])
            ua = np.log10(xa) if a == "p [GeV]" else xa
            eb = np.quantile(xb, [0.002, 0.998])
            A = np.linspace(*ea, 21); B = np.linspace(*eb, 21)
            ia, ib = np.digitize(ua, A) - 1, np.digitize(xb, B) - 1
            ok = (ia >= 0) & (ia < 20) & (ib >= 0) & (ib < 20)
            grids = [np.full((20, 20), np.nan) for _ in range(3)]
            for i in range(20):
                for j in range(20):
                    k = ok & (ia == i) & (ib == j)
                    if k.sum() >= 10:
                        r = m["radial"][k]
                        grids[0][j, i] = np.median(r); grids[1][j, i] = np.quantile(r, 0.95)
                        grids[2][j, i] = tail[k].mean()
            for ax, g, t in zip(row, grids, ("median [um]", "95 % point [um]", "tail fraction")):
                kw = dict(norm=matplotlib.colors.LogNorm()) if t != "tail fraction" else dict(vmin=0, vmax=max(0.2, np.nanmax(g)))
                im = ax.pcolormesh(A, B, g, shading="flat", **kw)
                fig.colorbar(im, ax=ax)
                ax.set_xlabel(("log10 " + a) if a == "p [GeV]" else a); ax.set_ylabel(b); ax.set_title(t)
        fig.suptitle("%s: radial error over phase space (cells with >= 10 tracks; tail = worst 5 %%, cut %.1f um)"
                     % (m["name"], cut))
        fig.tight_layout()
        fig.savefig(os.path.join(out, "figures", "phase_space_%s.png" % slug(m["name"])), dpi=110)
        plt.close(fig)


def tail_test(models, out):
    tails = {m["name"]: m["radial"] > np.quantile(m["radial"], TAIL) for m in models}
    names = list(tails)
    with open(os.path.join(out, "tables", "tail_overlap.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model"] + names)
        for a in names:
            w.writerow([a] + ["%.3f" % ((tails[a] & tails[b]).sum() / max(1, (tails[a] | tails[b]).sum())) for b in names])
    F = features(models[0])
    ay = np.abs(F["y at 5 m [mm]"])
    regions = {
        "p < 3 GeV": F["p [GeV]"] < 3,
        "|y| at 5 m > 600 mm": ay > 600,
        "p < 3 GeV and |y| at 5 m > 600 mm": (F["p [GeV]"] < 3) & (ay > 600),
        "y at 5 m > 600 mm": F["y at 5 m [mm]"] > 600,
        "|ty0| > 0.2": np.abs(F["ty0"]) > 0.2,
        "|tx0| > 0.25": np.abs(F["tx0"]) > 0.25,
    }
    with open(os.path.join(out, "tables", "tail_by_region.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "region", "share_of_all_tracks", "share_of_tail_tracks", "enrichment",
                    "median_in_region_um", "median_outside_um", "p95_in_region_um", "p95_outside_um"])
        for m in models:
            t = tails[m["name"]]
            for rn, k in regions.items():
                w.writerow([m["name"], rn, "%.4f" % k.mean(), "%.4f" % ((t & k).sum() / max(1, t.sum())),
                            "%.2f" % (((t & k).sum() / max(1, t.sum())) / max(1e-9, k.mean())),
                            "%.3g" % np.median(m["radial"][k]) if k.any() else "", "%.3g" % np.median(m["radial"][~k]),
                            "%.3g" % np.quantile(m["radial"][k], .95) if k.any() else "", "%.3g" % np.quantile(m["radial"][~k], .95)])
    # Shape test below 3 GeV: a loss that hurts every low-momentum track shifts the whole distribution
    # (ratio p95/median stays near the high-momentum value); a region effect stretches the tail only.
    with open(os.path.join(out, "tables", "shape_below_3GeV.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "median_below3", "median_above8", "median_ratio", "p95_over_median_below3",
                    "p95_over_median_above8", "below3_share_of_tail", "below3_share_of_tracks"])
        for m in models:
            p, r, t = m["p_gev"], m["radial"], tails[m["name"]]
            lo, hi = r[p < 3], r[p >= 8]
            w.writerow([m["name"], "%.3g" % np.median(lo), "%.3g" % np.median(hi), "%.2f" % (np.median(lo) / np.median(hi)),
                        "%.2f" % (np.quantile(lo, .95) / np.median(lo)), "%.2f" % (np.quantile(hi, .95) / np.median(hi)),
                        "%.3f" % ((t & (p < 3)).sum() / t.sum()), "%.3f" % (p < 3).mean()])
    fig, ax = plt.subplots(figsize=(1.1 * len(names) + 3, 0.9 * len(names) + 2))
    J = np.array([[(tails[a] & tails[b]).sum() / max(1, (tails[a] | tails[b]).sum()) for b in names] for a in names])
    im = ax.imshow(J, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, "%.2f" % J[i, j], ha="center", va="center", fontsize=6, color="w" if J[i, j] < .6 else "k")
    fig.colorbar(im, ax=ax, label="shared tail tracks / tail tracks of either (Jaccard)")
    ax.set_title("Do the same tracks fail in every model?")
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "tail_overlap.png"), dpi=130)
    plt.close(fig)
    # where the tail tracks sit, all models on one map
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, (a, b) in zip(axes, (("x at 5 m [mm]", "y at 5 m [mm]"), ("p [GeV]", "y at 5 m [mm]"))):
        ax.scatter(F[a], F[b], s=1, c="0.8", label="all test tracks")
        count = sum(tails[n].astype(int) for n in names)
        k = count > 0
        sc = ax.scatter(F[a][k], F[b][k], s=5, c=count[k], cmap="plasma", label="tail in >= 1 model")
        fig.colorbar(sc, ax=ax, label="number of models with the track in its tail")
        if a == "p [GeV]":
            ax.set_xscale("log")
        ax.set_xlabel(a); ax.set_ylabel(b)
    axes[0].legend(markerscale=4, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "tail_tracks_where.png"), dpi=130)
    plt.close(fig)


def cross_region(models, out):
    F = features(models[0])
    a = (np.abs(F["y at 5 m [mm]"]) > 600) | (np.abs(F["ty0"]) > 0.2)
    b = F["p [GeV]"] < 3
    cells = (("a: " + REGION_A, a), ("b: p < 3 GeV", b), ("c: both", a & b), ("d: neither", ~a & ~b))
    with open(os.path.join(out, "tables", "tail_cross_region.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model"] + ["tail_share_" + n[0] for n, _ in cells] + ["all_share_" + n[0] for n, _ in cells])
        for m in models:
            t = m["radial"] > np.quantile(m["radial"], TAIL)
            w.writerow([m["name"]] + ["%.4f" % ((t & k).sum() / t.sum()) for _, k in cells]
                       + ["%.4f" % k.mean() for _, k in cells])
    fig, ax = plt.subplots(figsize=(9, 6))
    for m in models:
        if m["name"] not in SPLIT_MODELS:
            continue
        for k, ls, tag in ((a & b, "-", "inside"), (~a & b, ":", "outside")):
            v = np.sort(m["radial"][k])
            ax.plot(v, 1 - np.arange(v.size) / v.size, ls=ls, lw=1.3, color=COLOUR[m["name"]],
                    label="%s, %s (%d tracks)" % (m["name"], tag, v.size))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("radial end error [um]"); ax.set_ylabel("fraction of tracks above")
    ax.legend(fontsize=6)
    ax.set_title("Below 3 GeV: survival inside (solid) and outside (dotted) " + REGION_A)
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "survival_below_3GeV_by_region.png"), dpi=130)
    plt.close(fig)


def slug(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_").lower()


def main():
    src, out = sys.argv[1], sys.argv[2]
    for d in ("figures", "tables"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    models = load(src)
    tables(models, out)
    fig_unbinned(models, out)
    fig_binned(models, out)
    maps(models, out)
    tail_test(models, out)
    cross_region(models, out)
    print("models:", [m["name"] for m in models])


if __name__ == "__main__":
    main()
