"""T4: is the reference itself accurate enough at high momentum?

On a subsample of the test tracks (up to TRACKS_PER_BIN per p bin, drawn with a
fixed seed), the end state at the last plane (7826.0 mm) from
  the stored reference      sixth-order explicit Runge-Kutta at 0.1 mm
  RK6 at 0.05 mm and 0.01 mm
  the exact Gauss-Legendre scheme, 8 stages, 256 steps (Newton sweeps of the
  whole track from the forward-Euler path, to a residual below 1e-10)
and the differences between them per p bin. A full-split RK6 at 0.01 mm would
take about a day on the login node, hence the subsample.

Writes results/t4_per_track.csv, results/t4_per_bin.csv, figures/t4_reference_accuracy.png
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BINS, CACHE, FIELD_MAP, FIGURES, RESULTS, STORE, TRACKS_KEY,  # noqa: E402
                    bin_of, bootstrap_band, write_rows)

from rkpinn.equation_of_motion.field_map import load_field_map               # noqa: E402
from rkpinn.equation_of_motion.lhcb import (DifferentiableLhcbEquationOfMotion,  # noqa: E402
                                            LhcbEquationOfMotion)
from rkpinn.evaluation.newton_sweep import forward_euler_path, one_sweep     # noqa: E402
from rkpinn.integrators.gauss_legendre_tableau import gauss_legendre_tableau  # noqa: E402
from rkpinn.integrators.runge_kutta_sixth_order import integrate_with_sixth_order  # noqa: E402
from rkpinn.predicted_track.track_layout import TrackLayout                  # noqa: E402
from rkpinn.run_record.store import Store                                    # noqa: E402
from rkpinn.track_data.load_tracks import load_tracks                        # noqa: E402

TRACKS_PER_BIN = 100
STEPS_RK6_MM = (0.05, 0.01)
GL_STEPS, GL_STAGES = 256, 8
RESIDUAL_TOLERANCE, MOST_SWEEPS = 1e-10, 10

tracks = load_tracks(Store(STORE), TRACKS_KEY)
test = tracks.test
momentum = np.asarray(test.momentum_gev)
bins = bin_of(momentum)


def subsample():
    rng = np.random.default_rng(4)
    picks = []
    for name, _, _ in BINS:
        idx = np.flatnonzero(bins == name)
        picks.append(np.sort(rng.choice(idx, min(TRACKS_PER_BIN, len(idx)), replace=False)))
    return np.concatenate(picks)


def cached(name, compute):
    path = os.path.join(CACHE, name + ".npz")
    if os.path.isfile(path):
        return np.load(path)["end"]
    started = time.time()
    end = compute()
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, end=end)
    print("%s: %.0f s" % (name, time.time() - started), flush=True)
    return end


def main():
    torch.set_num_threads(4)
    pick = subsample()
    start = np.asarray(test.start_state)[pick]
    stored = np.asarray(test.reference_states_on_planes)[pick, -1]
    eq = LhcbEquationOfMotion(load_field_map(FIELD_MAP))
    ends = {"RK6 0.1 mm (stored)": stored}
    ends["GL 8 stages 256 steps"] = cached("t4_gl_8x256", lambda: gl(start))
    for h in STEPS_RK6_MM:
        ends["RK6 %g mm" % h] = cached(
            "t4_rk6_%gmm" % h, lambda h=h: integrate_with_sixth_order(
                eq, start, tracks.first_plane_mm, tracks.last_plane_mm, step_length_mm=h))
    best = ends["RK6 0.01 mm"]
    pairs = [("RK6 0.1 mm (stored)", "RK6 0.01 mm"), ("RK6 0.05 mm", "RK6 0.01 mm"),
             ("GL 8 stages 256 steps", "RK6 0.01 mm"),
             ("RK6 0.1 mm (stored)", "GL 8 stages 256 steps")]
    per_track, per_bin = [], []
    rng = np.random.default_rng(1)
    for a, b in pairs:
        d = (ends[a][:, :4] - ends[b][:, :4]) * np.array([1e3, 1e3, 1, 1])
        for k, t in enumerate(pick):
            per_track.append(dict(pair="%s minus %s" % (a, b), track=int(t),
                                  p_gev=float(momentum[t]), p_bin=bins[t],
                                  dx_um=d[k, 0], dy_um=d[k, 1], dtx=d[k, 2], dty=d[k, 3]))
        for name, _, _ in BINS:
            m = bins[pick] == name
            for comp, j in (("x", 0), ("y", 1)):
                med, lo, hi = bootstrap_band(np.abs(d[m, j]), np.median, rng)
                per_bin.append(dict(pair="%s minus %s" % (a, b), p_bin=name, component=comp,
                                    number_of_tracks=int(m.sum()), median_abs_um=med,
                                    p16=lo, p84=hi, max_abs_um=float(np.abs(d[m, j]).max())))
    write_rows(os.path.join(RESULTS, "t4_per_track.csv"), per_track)
    write_rows(os.path.join(RESULTS, "t4_per_bin.csv"), per_bin)
    for r in per_bin:
        print(r)
    figure(per_bin, pairs)


def gl(start):
    diff = DifferentiableLhcbEquationOfMotion(load_field_map(FIELD_MAP))
    layout = TrackLayout(tracks.first_plane_mm, tracks.last_plane_mm, GL_STEPS,
                         gauss_legendre_tableau(GL_STAGES))
    parts = []
    for share in np.array_split(np.arange(len(start)), max(1, len(start) // 50)):
        track = forward_euler_path(diff, start[share], layout)
        residual, sweeps = np.inf, 0
        while residual > RESIDUAL_TOLERANCE and sweeps < MOST_SWEEPS:
            sweep = one_sweep(track, diff)
            track, residual, sweeps = sweep.track, sweep.largest_residual_after, sweeps + 1
        print("GL share of %d: %d sweeps, residual %.1e" % (len(share), sweeps, residual),
              flush=True)
        parts.append(np.asarray(track.final_state()))
    return np.concatenate(parts)


def figure(rows, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, comp in zip(axes, ("x", "y")):
        for k, (a, b) in enumerate(pairs):
            s = [r for r in rows if r["pair"] == "%s minus %s" % (a, b) and r["component"] == comp]
            v = np.array([r["median_abs_um"] for r in s])
            ax.errorbar(np.arange(len(s)), v,
                        yerr=[v - np.array([r["p16"] for r in s]),
                              np.array([r["p84"] for r in s]) - v],
                        marker="o", label="%s minus %s" % (a, b), color="C%d" % k)
        ax.set_yscale("log")
        ax.set_xticks(range(len(BINS)), [b[0] for b in BINS])
        ax.set_xlabel("p bin (GeV)")
        ax.set_title("median |difference| in %s at the last plane (um)" % comp)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "t4_reference_accuracy.png"), dpi=130)


if __name__ == "__main__":
    main()
