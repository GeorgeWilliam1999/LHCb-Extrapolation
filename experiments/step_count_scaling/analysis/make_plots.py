"""Figures and the worst-track table of the step-count scaling, from
../per_track/*.npz. Rerun after save_per_track_errors.py to add the 4- and
8-step runs when they end; every output is written again from what is there.

    PYTHONNOUSERSITE=1 PYTHONPATH=/data/bfys/gscriven/rkpinn_code/54f0ceb6/RK_Pinn_module/src \\
        OMP_NUM_THREADS=1 /data/bfys/gscriven/conda/envs/TE/bin/python make_plots.py

Writes, beside this file:
  error_against_steps.png     median and p95 radial error against N, fitted slopes
  distributions.png           radial error histograms, one curve per N
  by_momentum.png             median and p95 per momentum band against N
  resolution/<N>_<key>/       resolution and signed resolution against p (the
                              package's figure of the standard report)
  worst_tracks.csv            the 20 largest network errors per N
  worst_tracks_overlap.csv    how many worst tracks two numbers of steps share
"""
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402

from rkpinn.evaluation import conventions, resolution                     # noqa: E402
from rkpinn.evaluation.standard_report import write_figure_of_the_resolution  # noqa: E402
from rkpinn.run_record.store import Store                                 # noqa: E402
from rkpinn.track_data.load_tracks import load_tracks                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PER_TRACK = os.path.join(HERE, "..", "per_track")
STORE = "/data/bfys/gscriven/rkpinn_store"
TRACKS = "5558be31abeb"
TURQUOISE, GREEN, BLUE, RED = "#086A72", "#257548", "#1A5293", "#B3261E"
DPI = 160
WORST = 20
Z_OF_THE_STRAIGHT_LINE_MM = 5000.0
# seed of each 64-step run; every other N has seed 1 only
SEED_AT_64 = {"4a2ce9cd7133": 1, "3ab59d0cd0ad": 2, "e0d045abcb63": 3,
              "3a96648cde9e": 4, "713f38afa7a3": 5}
SEED_1_AT_64 = "4a2ce9cd7133"


def load():
    networks, exact = {}, {}
    for file in sorted(glob.glob(os.path.join(PER_TRACK, "*.npz"))):
        steps, tag = os.path.basename(file)[:-4].split("_", 1)
        data = dict(np.load(file))
        if tag == "exact":
            exact[int(steps)] = data
        else:
            networks[(int(steps), SEED_AT_64.get(tag, 1), tag)] = data
    return networks, exact


def seed_1(networks):
    return {n: d for (n, seed, key), d in networks.items()
            if seed == 1 and (n != 64 or key == SEED_1_AT_64)}


def key_of(networks, steps):
    return [key for (n, seed, key) in networks if n == steps and seed == 1][0]


def fit_slope(steps, values):
    return np.polyfit(np.log(steps), np.log(values), 1)[0]


def error_against_steps(networks, exact):
    net = seed_1(networks)
    figure, axis = plt.subplots(figsize=(7, 5))
    for data, colour, label in ((net, TURQUOISE, "network"), (exact, BLUE, "exact scheme")):
        n = np.array(sorted(data))
        for quantile, style, marker in ((0.5, "-", "o"), (0.95, "--", "s")):
            v = np.array([np.quantile(data[k]["radial_um"], quantile) for k in n])
            axis.plot(n, v, style, marker=marker, color=colour,
                      label="%s, %s (slope %.2f)" % (
                          label, "median" if quantile == 0.5 else "p95", fit_slope(n, v)))
    seeds = [d for (n, seed, key), d in networks.items() if n == 64]
    for quantile, marker in ((0.5, "o"), (0.95, "s")):
        axis.scatter([64] * len(seeds), [np.quantile(d["radial_um"], quantile) for d in seeds],
                     marker=marker, facecolors="none", edgecolors=GREEN, s=30, zorder=3,
                     label="network, 64 steps, seeds 1-5" if quantile == 0.5 else None)
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("number of steps N")
    axis.set_ylabel("radial endpoint error [um]")
    axis.set_title("Test endpoint error against the number of steps, 2 stages, cubic map\n"
                   "slopes: least-squares fit of log error on log N")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(os.path.join(HERE, "error_against_steps.png"), dpi=DPI)
    plt.close(figure)


def distributions(networks, exact):
    net = seed_1(networks)
    everything = np.concatenate([d["radial_um"] for d in list(net.values())
                                 + list(exact.values())])
    edges = np.logspace(np.log10(max(everything[everything > 0].min(), 1e-7)),
                        np.log10(everything.max()), 80)
    all_steps = sorted(set(net) | set(exact))
    ramp = mcolors.LinearSegmentedColormap.from_list("ramp", ["#9FD3D7", TURQUOISE, "#022326"])
    colour = {n: ramp(i / max(1, len(all_steps) - 1)) for i, n in enumerate(all_steps)}
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for axis, data, title in ((axes[0], net, "network"), (axes[1], exact, "exact scheme")):
        for n in sorted(data):
            counts, _ = np.histogram(data[n]["radial_um"], bins=edges)
            axis.stairs(counts, edges, color=colour[n], lw=1.3, label="N = %d" % n)
        axis.set_xscale("log")
        axis.set_xlabel("radial endpoint error [um]")
        axis.set_title(title)
        axis.legend(fontsize=7)
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("tracks per bin")
    figure.suptitle("Radial endpoint error of the 13,447 test tracks, 2 stages, cubic map")
    figure.tight_layout()
    figure.savefig(os.path.join(HERE, "distributions.png"), dpi=DPI)
    plt.close(figure)


def by_momentum(networks, exact):
    net = seed_1(networks)
    bands = conventions.MOMENTUM_BANDS
    ramp = mcolors.LinearSegmentedColormap.from_list("bands", [BLUE, TURQUOISE, GREEN])
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for axis, quantile in zip(axes, (0.5, 0.95)):
        for i, band in enumerate(bands):
            for data, style, label in ((net, "-", "network"), (exact, ":", "exact")):
                n = sorted(data)
                v = []
                for k in n:
                    mask = dict(conventions.momentum_bands(data[k]["p_gev"]))[band]
                    v.append(np.quantile(data[k]["radial_um"][mask], quantile))
                axis.plot(n, v, style, marker="o", ms=3, color=ramp(i / (len(bands) - 1)),
                          label="%s, %s" % (label, band))
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xlabel("number of steps N")
        axis.set_title("%s radial endpoint error per momentum band"
                       % ("median" if quantile == 0.5 else "95th percentile of the"))
        axis.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("radial endpoint error [um]")
    axes[1].legend(fontsize=6, ncol=2)
    figure.suptitle("Network solid, exact scheme dotted; 2 stages, cubic map, test split")
    figure.tight_layout()
    figure.savefig(os.path.join(HERE, "by_momentum.png"), dpi=DPI)
    plt.close(figure)


def resolution_figures(networks):
    for (n, seed, key), d in sorted(networks.items()):
        # the stored errors as predicted states against a zero reference, in the
        # millimetres and slopes the package's functions take
        predicted = np.stack([d["dx_um"] / 1e3, d["dy_um"] / 1e3, d["dtx"], d["dty"]], axis=1)
        reference = np.zeros_like(predicted)
        folder = os.path.join(HERE, "resolution", "%d_%s" % (n, key))
        os.makedirs(folder, exist_ok=True)
        name = "network, %d steps, 2 stages, seed %d (%s)" % (n, seed, key)
        write_figure_of_the_resolution(name, folder, {resolution.ENDPOINT: (
            resolution.histograms_of_resolution(predicted, reference, d["p_gev"], 60))})
        write_figure_of_the_resolution(name, folder, {resolution.ENDPOINT: (
            resolution.histograms_of_signed_resolution(predicted, reference, d["p_gev"], 60))},
            signed=True)


def worst_tracks(networks, exact):
    tracks = load_tracks(Store(STORE), TRACKS)
    start = tracks.test.start_state
    z0 = tracks.first_plane_mm
    y_line = np.abs(start[:, 1] + start[:, 3] * (Z_OF_THE_STRAIGHT_LINE_MM - z0))
    net = seed_1(networks)
    rows, worst = [], {}
    for n in sorted(net):
        d = net[n]
        order = np.argsort(d["radial_um"])[::-1][:WORST]
        worst[n] = set(order.tolist())
        e = exact.get(n)
        for rank, i in enumerate(order, 1):
            exact_um = e["radial_um"][i] if e is not None else np.nan
            exact_rank = (int((e["radial_um"] > exact_um).sum()) + 1
                          if e is not None else "")
            others = [m for m in sorted(net) if m != n and i in
                      set(np.argsort(net[m]["radial_um"])[::-1][:WORST].tolist())]
            rows.append(dict(
                N=n, run_key=key_of(networks, n), rank=rank, track_id=int(i),
                event=int(d["event"][i]), particle_in_event=int(d["particle_in_event"][i]),
                radial_um="%.6g" % d["radial_um"][i], p_gev="%.4g" % d["p_gev"][i],
                q=int(d["q"][i]), x0_mm="%.3f" % start[i, 0], y0_mm="%.3f" % start[i, 1],
                tx0="%.5f" % start[i, 2], ty0="%.5f" % start[i, 3],
                qop="%.6g" % start[i, 4], abs_y_line_at_5m_mm="%.2f" % y_line[i],
                exact_radial_um="%.6g" % exact_um, exact_rank_of_13447=exact_rank,
                also_in_worst_20_at_N=" ".join(map(str, others))))
    with open(os.path.join(HERE, "worst_tracks.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    steps = sorted(worst)
    with open(os.path.join(HERE, "worst_tracks_overlap.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["N"] + steps)
        for a in steps:
            writer.writerow([a] + [len(worst[a] & worst[b]) for b in steps])
    union = set().union(*worst.values())
    print("worst %d: %d distinct tracks over %d values of N; in all: %d"
          % (WORST, len(union), len(steps), len(set.intersection(*worst.values()))))
    print("|y| of the straight line at 5 m, worst tracks: median %.0f mm; all tracks: median "
          "%.0f mm" % (np.median(y_line[list(union)]), np.median(y_line)))
    print("p of the worst tracks: median %.3g GeV, largest %.3g GeV"
          % (np.median(start_p := tracks.test.momentum_gev[list(union)]), start_p.max()))


def main():
    networks, exact = load()
    error_against_steps(networks, exact)
    distributions(networks, exact)
    by_momentum(networks, exact)
    resolution_figures(networks)
    worst_tracks(networks, exact)


if __name__ == "__main__":
    main()
