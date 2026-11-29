"""T3: how many training tracks, and how many first-round training states of the
per-track straight-line run (Broyden, seed 1), fall in each momentum bin; with
the validation and test counts beside them.

Writes results/t3_tracks_per_bin.csv and figures/t3_tracks_per_bin.png.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BINS, FIGURES, RESULTS, STORE, TRACKS_KEY, load_run, write_rows  # noqa: E402

from rkpinn.losses.cost_weighted import momentum_gev                     # noqa: E402
from rkpinn.run_record.store import Store                                # noqa: E402
from rkpinn.track_data.load_tracks import load_tracks                    # noqa: E402

RUN = "4a2ce9cd7133"


def main():
    tracks = load_tracks(Store(STORE), TRACKS_KEY)
    run, _ = load_run(RUN)
    first = momentum_gev(np.asarray(run.first_round.states)[:, 4])
    sets = {"training tracks": tracks.training.momentum_gev,
            "validation tracks": tracks.validation.momentum_gev,
            "test tracks": tracks.test.momentum_gev,
            "first-round training states, %s" % RUN: first}
    rows = []
    for name, low, high in BINS:
        row = dict(p_bin=name)
        for label, p in sets.items():
            n = int(((p >= low) & (p < high)).sum())
            row[label] = n
            row[label + ", fraction"] = n / len(p)
        rows.append(row)
    write_rows(os.path.join(RESULTS, "t3_tracks_per_bin.csv"), rows)
    for r in rows:
        print(r)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(BINS))
    for i, label in enumerate(sets):
        ax.bar(x + 0.2 * (i - 1.5), [r[label + ", fraction"] for r in rows], 0.2, label=label)
    ax.set_xticks(x, [b[0] for b in BINS])
    ax.set_yscale("log")
    ax.set_xlabel("p bin (GeV)")
    ax.set_ylabel("fraction of the set")
    ax.legend(fontsize=8)
    ax.set_title("Tracks per momentum bin, track set %s" % TRACKS_KEY)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "t3_tracks_per_bin.png"), dpi=130)


if __name__ == "__main__":
    main()
