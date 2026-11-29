"""T0: per-track endpoint errors (x, y, tx, ty, signed) of the cubic runs and of
the exact 2-stage Gauss-Legendre scheme and RK4 at 64 steps, on the 13,447 test
tracks of 5558be31abeb, against the sixth-order reference at 0.1 mm.

Writes
  results/t0_per_track_<label>.csv     one row per track and per run
  results/t0_per_bin.csv               median |err| and p95 per bin, 68% bootstrap bands
  results/t0_phase_space_above_20gev.csv   median |dx| in quartiles of |y|, |tx|, |ty|, x0
  figures/t0_endpoint_error_per_bin.png
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BINS, CACHE, COMPONENTS, FACTORS, FIELD_MAP, FIGURES, RESULTS, RUNS,  # noqa: E402
                    STORE, TRACKS_KEY, bin_of, bootstrap_band, carried_end_states, p95,
                    write_rows)

from rkpinn.equation_of_motion.field_map import load_field_map          # noqa: E402
from rkpinn.equation_of_motion.lhcb import LhcbEquationOfMotion          # noqa: E402
from rkpinn.run_record.store import Store                                # noqa: E402
from rkpinn.track_data.exact_states import load_exact_states             # noqa: E402
from rkpinn.track_data.load_tracks import load_tracks                    # noqa: E402

STEPS, STAGES = 64, 2

store = Store(STORE)
tracks = load_tracks(store, TRACKS_KEY)
test = tracks.test
reference = test.reference_states_on_planes[:, -1]
momentum = test.momentum_gev
start = np.asarray(test.start_state)
charge = np.sign(start[:, 4])
bins = bin_of(momentum)


def rk4_end():
    path = os.path.join(CACHE, "rk4_064_steps_end.npz")
    if os.path.isfile(path):
        return np.load(path)["end"]
    equation = LhcbEquationOfMotion(load_field_map(FIELD_MAP))
    h = tracks.length_mm / STEPS
    S = np.array(start, dtype=np.float64)
    for z in tracks.start_planes_mm(STEPS):
        k1 = equation.rates(S, z)
        k2 = equation.rates(S + 0.5 * h * k1, z + 0.5 * h)
        k3 = equation.rates(S + 0.5 * h * k2, z + 0.5 * h)
        k4 = equation.rates(S + h * k3, z + h)
        S = S + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, end=S)
    return S


def signed_errors(end):
    return (np.asarray(end)[:, :4] - reference[:, :4]) * FACTORS


def per_track_rows(label, key, err):
    return [dict(scheme=label, run_key=key, track=i, p_gev=float(momentum[i]),
                 charge=int(charge[i]), p_bin=bins[i], x0_mm=float(start[i, 0]),
                 y0_mm=float(start[i, 1]), tx0=float(start[i, 2]), ty0=float(start[i, 3]),
                 dx_um=float(err[i, 0]), dy_um=float(err[i, 1]), dtx=float(err[i, 2]),
                 dty=float(err[i, 3]), radial_um=float(np.hypot(err[i, 0], err[i, 1])))
            for i in range(len(err))]


def bin_rows(label, key, err, rng):
    rows = []
    radial = np.hypot(err[:, 0], err[:, 1])
    quantities = dict(zip(COMPONENTS, np.abs(err).T), radial=radial)
    for name, _, _ in BINS:
        m = bins == name
        for quantity, values in quantities.items():
            med, mlo, mhi = bootstrap_band(values[m], np.median, rng)
            q95, qlo, qhi = bootstrap_band(values[m], p95, rng)
            rows.append(dict(scheme=label, run_key=key, p_bin=name, quantity=quantity,
                             unit="um" if quantity in ("x", "y", "radial") else "slope",
                             number_of_tracks=int(m.sum()), median_abs=med,
                             median_abs_p16=mlo, median_abs_p84=mhi, p95_abs=q95,
                             p95_abs_p16=qlo, p95_abs_p84=qhi))
    return rows


def phase_space_rows(label, key, err):
    rows = []
    high = momentum > 20.0
    variables = {"|y| at the start, mm": np.abs(start[:, 1]), "|tx|": np.abs(start[:, 2]),
                 "|ty|": np.abs(start[:, 3]), "x at the start, mm": start[:, 0],
                 "|x| at the start, mm": np.abs(start[:, 0])}
    for name, v in variables.items():
        edges = np.quantile(v[high], [0, 0.25, 0.5, 0.75, 1.0])
        for k in range(4):
            m = high & (v >= edges[k]) & (v <= edges[k + 1])
            rows.append(dict(scheme=label, run_key=key, variable=name, quartile=k + 1,
                             low=float(edges[k]), high=float(edges[k + 1]),
                             number_of_tracks=int(m.sum()),
                             median_abs_dx_um=float(np.median(np.abs(err[m, 0]))),
                             median_abs_dy_um=float(np.median(np.abs(err[m, 1])))))
    return rows


def main():
    rng = np.random.default_rng(20261129)
    schemes = []
    exact = load_exact_states(store, TRACKS_KEY, "test", STEPS, STAGES)[0][:, -1]
    schemes.append(("exact Gauss-Legendre 64x2", "exact", signed_errors(exact)))
    schemes.append(("RK4 64 steps", "rk4", signed_errors(rk4_end())))
    for label, keys in RUNS.items():
        for key in keys:
            end, round_number = carried_end_states(key)
            err = signed_errors(end)
            print("%s %s round %d: radial median %.4f um" % (
                label, key, round_number, np.median(np.hypot(err[:, 0], err[:, 1]))),
                flush=True)
            schemes.append((label, key, err))

    per_bin, phase = [], []
    by_label = {}
    for label, key, err in schemes:
        by_label.setdefault(label, []).append(per_track_rows(label, key, err))
        per_bin += bin_rows(label, key, err, rng)
        phase += phase_space_rows(label, key, err)
    for label, parts in by_label.items():
        slug = label.replace(",", "").replace(" ", "_").replace("-", "_")
        write_rows(os.path.join(RESULTS, "t0_per_track_%s.csv" % slug),
                   [r for part in parts for r in part])
    write_rows(os.path.join(RESULTS, "t0_per_bin.csv"), per_bin)
    write_rows(os.path.join(RESULTS, "t0_phase_space_above_20gev.csv"), phase)
    figure(per_bin)


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [b[0] for b in BINS]
    labels = list(dict.fromkeys(r["scheme"] for r in rows))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for ax, quantity, stat in [(axes[0, 0], "x", "median_abs"), (axes[0, 1], "x", "p95_abs"),
                               (axes[1, 0], "y", "median_abs"), (axes[1, 1], "radial", "median_abs")]:
        for j, label in enumerate(labels):
            sel = [r for r in rows if r["scheme"] == label and r["quantity"] == quantity]
            keys = list(dict.fromkeys(r["run_key"] for r in sel))
            for i, key in enumerate(keys):
                y = [next(r for r in sel if r["run_key"] == key and r["p_bin"] == n) for n in names]
                v = np.array([r[stat] for r in y])
                lo = np.array([r[stat + "_p16"] for r in y])
                hi = np.array([r[stat + "_p84"] for r in y])
                xs = np.arange(len(names)) + 0.04 * (i - 2)
                ax.errorbar(xs, v, yerr=[v - lo, hi - v], color="C%d" % j, marker="o", ms=3,
                            lw=1, alpha=0.8, label=label if i == 0 else None)
        ax.set_yscale("log")
        ax.set_title("%s, %s (um)" % (quantity, stat.replace("_abs", " |error|")))
        ax.set_xticks(range(len(names)), names)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("p bin (GeV)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Endpoint error per momentum bin, 64 steps x 2 stages, cubic map, test split "
                 "(13,447 tracks); bars: bootstrap 68%")
    fig.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, "t0_endpoint_error_per_bin.png"), dpi=130)


if __name__ == "__main__":
    main()
