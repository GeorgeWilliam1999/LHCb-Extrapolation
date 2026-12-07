"""T5: per-bin endpoint errors of the signed-scale runs at their latest round,
against the unsigned runs of the same seed (a) at the SAME round and (b) at the
round of their final test report, on the 13,447 test tracks of 5558be31abeb
(T0 logic, ../../analysis/t0_endpoint_errors.py). If an unsigned run has no
snapshot of the matched round, its final round stands in (column `round`).

Besides the T0 p bins, the rows carry "all" (the whole split), "above 35" and
"above 50" (the pooled bins above 35 and 50 GeV).

Writes
  results/t5_per_bin.csv               median |dx|, |dy| (and p95) per p bin, 68% bootstrap bands
  results/t5_signed_dx_by_charge.csv   median signed dx by charge per p bin
  figures/t5_abs_dx_per_bin.png        median |dx| per p bin, unsigned against signed, both seeds
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "analysis"))
from common import (BINS, CACHE, STORE, TRACKS_KEY, bin_of, bootstrap_band,  # noqa: E402
                    carried_end_states, p95, write_rows)

from rkpinn.run_record.store import Store                                # noqa: E402
from rkpinn.track_data.load_tracks import load_tracks                    # noqa: E402

RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
# signed run, unsigned run of the same seed
PAIRS = [("seed 1", "577624942899", "4a2ce9cd7133"),
         ("seed 2", "bd7684d62753", "3ab59d0cd0ad")]

store = Store(STORE)
test = load_tracks(store, TRACKS_KEY).test
reference = np.asarray(test.reference_states_on_planes)[:, -1]
momentum = np.asarray(test.momentum_gev)
charge = np.sign(np.asarray(test.start_state)[:, 4])
bins = bin_of(momentum)
# the T0 bins, then the whole split and the pooled bins above 35 and 50 GeV
SELECTIONS = ([(name, bins == name) for name, _, _ in BINS]
              + [("all", np.ones(len(bins), bool)), ("above 35", momentum >= 35.0),
                 ("above 50", momentum >= 50.0)])


def rounds_of(key):
    names = os.listdir(os.path.join(STORE, "runs", key, "snapshots"))
    return sorted(int(n.split("_")[1]) for n in names if n.startswith("round_"))


def latest_round(key):
    return rounds_of(key)[-1]


def end_states_at_round(key, round_number):
    """The predicted end states of the test tracks at one round, cached."""
    path = os.path.join(CACHE, "end_states_%s_round_%04d.npz" % (key, round_number))
    if os.path.isfile(path):
        with np.load(path) as loaded:
            return loaded["end"]
    from rkpinn.run_record.configuration import read_configuration
    from rkpinn.training.checkpoints import RunFolder
    from rkpinn.training.round_trainer import build_run
    folder = RunFolder(store, key)
    run = build_run(read_configuration(folder.path("configuration.yaml")), store,
                    folder.constants())
    run.network.load_state_dict(folder.weights_of_round(round_number))
    with torch.no_grad():
        whole = run.network.whole_track(run.tracks.split("test").start_state, run.layout)
    end = whole.states_on_planes()[:, -1]
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, end=end, round=round_number)
    return end


def main():
    torch.set_num_threads(4)
    rng = np.random.default_rng(20261203)
    per_bin, by_charge = [], []
    for seed, signed, unsigned in PAIRS:
        round_number = latest_round(signed)
        matched = round_number if round_number in rounds_of(unsigned) else latest_round(unsigned)
        final_end, final_round = carried_end_states(unsigned)
        cases = (("signed", "latest round", signed, round_number,
                  end_states_at_round(signed, round_number)),
                 ("unsigned", "matched round", unsigned, matched,
                  end_states_at_round(unsigned, matched)),
                 ("unsigned", "final test report", unsigned, final_round, final_end))
        for scale, comparison, key, rnd, end in cases:
            err = (np.asarray(end)[:, :2] - reference[:, :2]) * 1e3
            print("%s %s (%s) %s round %d: median |dx| %.4f um, |dy| %.4f um" % (
                seed, scale, comparison, key, rnd, np.median(np.abs(err[:, 0])),
                np.median(np.abs(err[:, 1]))), flush=True)
            for name, m in SELECTIONS:
                for quantity, values in (("x", np.abs(err[:, 0])), ("y", np.abs(err[:, 1]))):
                    med, mlo, mhi = bootstrap_band(values[m], np.median, rng)
                    q95, qlo, qhi = bootstrap_band(values[m], p95, rng)
                    per_bin.append(dict(seed=seed, scale=scale, comparison=comparison,
                                        run_key=key, round=rnd, p_bin=name, quantity=quantity,
                                        number_of_tracks=int(m.sum()), median_abs_um=med,
                                        median_abs_p16=mlo, median_abs_p84=mhi, p95_abs_um=q95,
                                        p95_abs_p16=qlo, p95_abs_p84=qhi))
                for qq, cname in ((1, "positive"), (-1, "negative")):
                    m2 = m & (charge == qq)
                    med, lo, hi = bootstrap_band(err[m2, 0], np.median, rng)
                    by_charge.append(dict(seed=seed, scale=scale, comparison=comparison,
                                          run_key=key, round=rnd, p_bin=name, charge=cname,
                                          number_of_tracks=int(m2.sum()),
                                          median_signed_dx_um=med, p16=lo, p84=hi,
                                          mean_signed_dx_um=float(err[m2, 0].mean())))
    write_rows(os.path.join(RESULTS, "t5_per_bin.csv"), per_bin)
    write_rows(os.path.join(RESULTS, "t5_signed_dx_by_charge.csv"), by_charge)
    figure(per_bin)


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [b[0] for b in BINS]
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (seed, _, _) in enumerate(PAIRS):
        for scale, comparison, colour in (("unsigned", "final test report", "0.6"),
                                          ("unsigned", "matched round", "C0"),
                                          ("signed", "latest round", "C3")):
            sel = [next(r for r in rows if r["seed"] == seed and r["comparison"] == comparison
                        and r["quantity"] == "x" and r["p_bin"] == n) for n in names]
            v = np.array([r["median_abs_um"] for r in sel])
            lo = np.array([r["median_abs_p16"] for r in sel])
            hi = np.array([r["median_abs_p84"] for r in sel])
            xs = np.arange(len(names)) + 0.08 * (i - 0.5)
            ax.errorbar(xs, v, yerr=[v - lo, hi - v], color=colour, marker="os"[i], ms=4,
                        lw=1, ls="-" if i == 0 else "--",
                        label="%s scale, %s, %s (round %d)" % (scale, seed, comparison,
                                                                      sel[0]["round"]))
    ax.set_yscale("log")
    ax.set_xticks(range(len(names)), names)
    ax.set_xlabel("p bin (GeV)")
    ax.set_ylabel("median |dx| at the endpoint (um)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Per-track scale with and without the sign of q/p,\n"
                 "test split (13,447 tracks); bars: bootstrap 68%", fontsize=10)
    fig.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, "t5_abs_dx_per_bin.png"), dpi=130)


if __name__ == "__main__":
    main()
