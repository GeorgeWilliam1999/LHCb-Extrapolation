"""T2: the stage corrections of the straight-line networks against q/p.

For every test track and every step, from the reference state on the step's
start plane:
  network stage state  S_net,i   (the network applied once)
  exact stage state    S_ex,i    (the Gauss-Legendre stage equations
                                  S_i = s + h sum_j a_ij f(S_j, z + c_j h),
                                  solved by fixed-point iteration to 1e-13 mm)
  straight line        L_i = (x + tx c_i h, y + ty c_i h, tx, ty)
  network correction   S_net,i - L_i;  exact correction  S_ex,i - L_i
  raw output           what the body emits, and the raw output the exact
                       correction needs: (S_ex,i - L_i) / scale
  stage residual       S_net,i - (s + h sum_j a_ij f(S_net,j))

Binned in signed q/p (1/GeV), fine near 0 for p > 20 GeV; x and y apart.
Also: the signed endpoint x error by charge per p bin (from the T0 cache).

Writes
  results/t2_per_track_<key>.csv     per track: medians over steps and stages
  results/t2_per_qop_bin.csv         per run, stage, component and q/p bin
  results/t2_residual_per_p_bin.csv  stage residual size per p bin
  results/t2_signed_endpoint_by_charge.csv
  figures/t2_stage_corrections.png
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BINS, CACHE, FIGURES, RESULTS, bin_of, bootstrap_band,  # noqa: E402
                    carried_end_states, load_run, write_rows)

RUNS_OF_T2 = {"4a2ce9cd7133": "per-track scale, Broyden, seed 1",
              "400182ba3233": "per-track scale, L-BFGS, seed 1",
              "2382b5d314a5": "global scale, L-BFGS, seed 1"}
P_EDGES = [1.0, 3.0, 8.0, 20.0, 35.0, 50.0, 80.0, 120.0, 200.0]
QOP_EDGES = np.unique(np.concatenate([-1.0 / np.array(P_EDGES), 1.0 / np.array(P_EDGES)]))
# component: (index, factor); positions in um, slopes in microradians (the
# columns named _um hold microradians for tx and ty)
COMP = {"x": (0, 1e3), "y": (1, 1e3), "tx": (2, 1e6), "ty": (3, 1e6)}
TOLERANCE_MM = 1e-13
MOST_ITERATIONS = 60
ROWS = 8192


def stages_of_one_run(key):
    path = os.path.join(CACHE, "t2_stages_%s.npz" % key)
    if os.path.isfile(path):
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    run, _ = load_run(key)
    net, layout, eq = run.network, run.layout, run.equation_of_motion
    test = run.tracks.split("test")
    steps = layout.number_of_steps
    on = run.tracks.planes_a_step_starts_on(steps)
    reference = np.asarray(test.reference_states_on_planes)[:, on]       # (n, S, 5)
    planes = np.asarray(layout.start_planes_mm)
    A = np.asarray(layout.tableau.stage_matrix)
    c = np.asarray(layout.tableau.nodes)
    q, h = len(c), layout.step_length_mm
    n = len(reference)
    out = {k: np.empty((n, steps, q, 4)) for k in
           ("net", "exact", "line", "raw", "scale", "residual")}
    for s in range(steps):
        states = reference[:, s]
        z0 = planes[s]
        for i in range(0, n, ROWS):
            st = torch.as_tensor(states[i:i + ROWS])
            pl = torch.full((len(st),), float(z0), dtype=torch.float64)
            with torch.no_grad():
                raw = net.raw(st, pl)[:, :q].numpy()
                emitted = net.forward(st, pl)[:, :q].numpy()
                line = net.output_form.straight_line(st)[:, :q].numpy()
                scale = np.broadcast_to(
                    np.asarray(net.output_form.scale(st, pl)), raw.shape).copy()
            out["raw"][i:i + ROWS, s], out["net"][i:i + ROWS, s] = raw, emitted
            out["line"][i:i + ROWS, s], out["scale"][i:i + ROWS, s] = line, scale
        s0 = states
        qop = s0[:, 4:5]

        def rhs(S4):
            f = [eq.rates(np.concatenate([S4[:, j], qop], axis=1), z0 + c[j] * h)[:, :4]
                 for j in range(q)]
            return s0[:, None, :4] + h * np.einsum("ij,njk->nik", A, np.stack(f, axis=1))

        net_stages = out["net"][:, s]
        out["residual"][:, s] = net_stages - rhs(net_stages)
        S = net_stages.copy()
        for it in range(MOST_ITERATIONS):
            new = rhs(S)
            change = np.abs(new[..., :2] - S[..., :2]).max()
            S = new
            if change < TOLERANCE_MM:
                break
        out["exact"][:, s] = S
        print("%s step %d: %d iterations, last change %.1e mm" % (key, s, it + 1, change),
              flush=True)
    out["qop_signed_per_gev"] = np.sign(reference[:, 0, 4]) / np.asarray(test.momentum_gev)
    out["momentum_gev"] = np.asarray(test.momentum_gev)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, **out)
    return out


def summaries(key, label, d, rng):
    qop = d["qop_signed_per_gev"]
    p = d["momentum_gev"]
    net_corr = d["net"] - d["line"]
    ex_corr = d["exact"] - d["line"]
    need_raw = np.divide(ex_corr, d["scale"])
    q = net_corr.shape[2]
    rows = []
    for name, (j, f) in COMP.items():
        for i in range(q):
            nc = net_corr[:, :, i, j] * f
            ec = ex_corr[:, :, i, j] * f
            diff = nc - ec
            ratio = np.divide(nc, ec, out=np.full_like(nc, np.nan), where=np.abs(ec) > 1e-9)
            for b in range(len(QOP_EDGES) - 1):
                lo, hi = QOP_EDGES[b], QOP_EDGES[b + 1]
                m = (qop >= lo) & (qop < hi)
                if not m.any():
                    continue
                r = ratio[m].ravel()
                r = r[np.isfinite(r)]
                dif = diff[m].ravel()
                med_ratio, rlo, rhi = bootstrap_band(r, np.median, rng, number=200)
                med_dif, dlo, dhi = bootstrap_band(dif, np.median, rng, number=200)
                rows.append(dict(
                    run_key=key, run=label, stage=i + 1, component=name,
                    qop_low_per_gev=lo, qop_high_per_gev=hi,
                    p_range=("q<0, p %.0f-%.0f GeV" % (-1 / lo, -1 / hi) if hi <= 0 else
                             "q>0, p %.0f-%.0f GeV" % (1 / hi, 1 / lo)),
                    number_of_tracks=int(m.sum()),
                    median_exact_correction_um=float(np.median(ec[m])),
                    median_network_correction_um=float(np.median(nc[m])),
                    median_ratio_network_over_exact=med_ratio, ratio_p16=rlo, ratio_p84=rhi,
                    median_signed_difference_um=med_dif, difference_p16=dlo,
                    difference_p84=dhi,
                    median_abs_difference_um=float(np.median(np.abs(dif))),
                    median_abs_exact_correction_um=float(np.median(np.abs(ec[m]))),
                    relative_error_median=float(np.median(np.abs(dif)) /
                                                max(np.median(np.abs(ec[m])), 1e-30)),
                    median_raw_output=float(np.median(d["raw"][m][:, :, i, j])),
                    median_raw_needed=float(np.median(need_raw[m][:, :, i, j])),
                    median_abs_raw_minus_needed=float(np.median(np.abs(
                        d["raw"][m][:, :, i, j] - need_raw[m][:, :, i, j])))))
    residual_rows = []
    bins = bin_of(p)
    for name, (j, f) in COMP.items():
        res = np.abs(d["residual"][..., j]).max(axis=2) * f      # worst stage, (n, S)
        stage_err = np.abs(d["net"][..., j] - d["exact"][..., j]).max(axis=2) * f
        for b, _, _ in BINS:
            m = bins == b
            med, lo, hi = bootstrap_band(np.median(res[m], axis=1), np.median, rng)
            med_e, lo_e, hi_e = bootstrap_band(np.median(stage_err[m], axis=1), np.median, rng)
            residual_rows.append(dict(
                run_key=key, run=label, component=name, p_bin=b, number_of_tracks=int(m.sum()),
                median_stage_residual_um=med, residual_p16=lo, residual_p84=hi,
                p95_stage_residual_um=float(np.quantile(res[m], 0.95)),
                median_stage_error_um=med_e, stage_error_p16=lo_e, stage_error_p84=hi_e,
                median_abs_exact_correction_um=float(np.median(np.abs(
                    (d["exact"] - d["line"])[m][..., j]).max(axis=2)) * f)))
    per_track = []
    rx = np.abs(d["residual"][..., 0]).max(axis=2) * 1e3
    ex = np.abs(d["net"][..., 0] - d["exact"][..., 0]).max(axis=2) * 1e3
    ey = np.abs(d["net"][..., 1] - d["exact"][..., 1]).max(axis=2) * 1e3
    for t in range(len(p)):
        per_track.append(dict(run_key=key, track=t, p_gev=float(p[t]),
                              qop_signed_per_gev=float(qop[t]),
                              median_over_steps_stage_error_x_um=float(np.median(ex[t])),
                              median_over_steps_stage_error_y_um=float(np.median(ey[t])),
                              median_over_steps_stage_residual_x_um=float(np.median(rx[t])),
                              max_over_steps_stage_error_x_um=float(ex[t].max())))
    return rows, residual_rows, per_track


def signed_by_charge(rng):
    from rkpinn.run_record.store import Store
    from rkpinn.track_data.load_tracks import load_tracks
    from common import RUNS, STORE, TRACKS_KEY
    test = load_tracks(Store(STORE), TRACKS_KEY).test
    ref = np.asarray(test.reference_states_on_planes)[:, -1]
    charge = np.sign(np.asarray(test.start_state)[:, 4])
    bins = bin_of(np.asarray(test.momentum_gev))
    rows = []
    for label in ("straight line, per-track scale, Broyden",
                  "straight line, per-track scale, L-BFGS",
                  "straight line, global scale, L-BFGS"):
        for key in RUNS[label]:
            end, _ = carried_end_states(key)
            dx = (end[:, 0] - ref[:, 0]) * 1e3
            for b, _, _ in BINS:
                for qq, cname in ((1, "positive"), (-1, "negative")):
                    m = (bins == b) & (charge == qq)
                    med, lo, hi = bootstrap_band(dx[m], np.median, rng)
                    rows.append(dict(run=label, run_key=key, p_bin=b, charge=cname,
                                     number_of_tracks=int(m.sum()),
                                     median_signed_dx_um=med, p16=lo, p84=hi,
                                     mean_signed_dx_um=float(dx[m].mean())))
    return rows


def figure(rows, residual_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for k, (key, label) in enumerate(RUNS_OF_T2.items()):
        sel = [r for r in rows if r["run_key"] == key and r["stage"] == 2]
        for name, ls in (("x", "-"), ("tx", "--")):
            s = [r for r in sel if r["component"] == name]
            mid = [0.5 * (r["qop_low_per_gev"] + r["qop_high_per_gev"]) for r in s]
            axes[0, 0].plot(mid, [r["median_ratio_network_over_exact"] for r in s], ls,
                            marker="o", ms=3, color="C%d" % k, label="%s, %s" % (label, name))
            axes[0, 1].plot(mid, [r["relative_error_median"] for r in s], ls, marker="o",
                            ms=3, color="C%d" % k)
            axes[0, 2].plot(mid, [r["median_raw_output"] for r in s], ls, marker="o", ms=3,
                            color="C%d" % k)
            axes[0, 2].plot(mid, [r["median_raw_needed"] for r in s], ":", marker="x", ms=4,
                            color="C%d" % k)
        res = [r for r in residual_rows if r["run_key"] == key]
        for name, ls in (("x", "-"), ("tx", "--")):
            s = [r for r in res if r["component"] == name]
            xs = np.arange(len(s))
            axes[1, 0].plot(xs, [r["median_stage_residual_um"] for r in s], ls, marker="o",
                            color="C%d" % k, label="%s, %s" % (label, name))
            axes[1, 1].plot(xs, [r["median_stage_error_um"] for r in s], ls, marker="o",
                            color="C%d" % k)
            axes[1, 2].plot(xs, np.array([r["median_stage_error_um"] for r in s]) /
                            np.array([r["median_abs_exact_correction_um"] for r in s]), ls,
                            marker="o", color="C%d" % k)
    for ax in axes[0]:
        ax.set_xscale("symlog", linthresh=0.005)
        ax.set_xlabel("signed q/p (1/GeV); |q/p| < 0.05 is p > 20 GeV")
        ax.grid(alpha=0.3)
        ax.axvline(0, color="k", lw=0.5)
    axes[0, 0].set_title("stage 2: median network / exact correction")
    axes[0, 0].legend(fontsize=6)
    axes[0, 1].set_title("stage 2: median |net - exact| / median |exact correction|")
    axes[0, 1].set_yscale("log")
    axes[0, 2].set_title("stage 2: raw output (o) and raw output needed (x)")
    for ax in axes[1]:
        ax.set_xticks(range(len(BINS)), [b[0] for b in BINS])
        ax.set_xlabel("p bin (GeV)")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[1, 0].set_title("median stage-equation residual, worst stage (um; urad for tx)")
    axes[1, 0].legend(fontsize=6)
    axes[1, 1].set_title("median |stage error| vs exact stages (um; urad for tx)")
    axes[1, 2].set_title("stage error / exact correction")
    fig.suptitle("Single application from the reference state, 64 steps x 2 stages, test split")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "t2_stage_corrections.png"), dpi=130)


def main():
    torch.set_num_threads(4)
    rng = np.random.default_rng(29112026)
    rows, residual_rows = [], []
    for key, label in RUNS_OF_T2.items():
        d = stages_of_one_run(key)
        r, rr, per_track = summaries(key, label, d, rng)
        rows += r
        residual_rows += rr
        write_rows(os.path.join(RESULTS, "t2_per_track_%s.csv" % key), per_track)
    write_rows(os.path.join(RESULTS, "t2_per_qop_bin.csv"), rows)
    write_rows(os.path.join(RESULTS, "t2_residual_per_p_bin.csv"), residual_rows)
    write_rows(os.path.join(RESULTS, "t2_signed_endpoint_by_charge.csv"), signed_by_charge(rng))
    figure(rows, residual_rows)


if __name__ == "__main__":
    main()
