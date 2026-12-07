"""Per-track test endpoint errors against the RK6 reference, for the chained
straight-line network at each number of steps, and for the exact 2-stage
Gauss-Legendre scheme (no network) at the same numbers of steps.

Writes per_track/<N>_<key>.npz (network runs) and per_track/<N>_exact.npz,
then analysis/summary.csv. A run that is not plateaued or at its cap is
skipped. Rerun to add the 4- and 8-step runs when they end; files already
written are left as they are.

    PYTHONNOUSERSITE=1 PYTHONPATH=/data/bfys/gscriven/rkpinn_code/54f0ceb6/RK_Pinn_module/src \\
        OMP_NUM_THREADS=1 /data/bfys/gscriven/conda/envs/TE/bin/python save_per_track_errors.py
"""
import csv
import json
import os

import numpy as np
import torch

from rkpinn.evaluation import conventions
from rkpinn.losses.cost_weighted import momentum_gev
from rkpinn.run_record.configuration import read_configuration
from rkpinn.run_record.store import Store
from rkpinn.track_data.exact_states import load_exact_states
from rkpinn.track_data.load_tracks import load_tracks
from rkpinn.training.checkpoints import RunFolder
from rkpinn.training.round_trainer import build_run

STORE = "/data/bfys/gscriven/rkpinn_store"
TRACKS = "5558be31abeb"
SPLIT = "test"
STAGES = 2
HERE = os.path.dirname(os.path.abspath(__file__))
# (steps, seed, key): straight line, per-track scale, self-scaled Broyden, cubic map
RUNS = [(4, 1, "6463d30ace4c"), (8, 1, "7754c23f6937"), (16, 1, "c08a9da58999"),
        (32, 1, "1978be93a5c3"), (64, 1, "4a2ce9cd7133"), (64, 2, "3ab59d0cd0ad"),
        (64, 3, "e0d045abcb63"), (64, 4, "3a96648cde9e"), (64, 5, "713f38afa7a3"),
        (128, 1, "29a416b77582"), (256, 1, "df310a272e1a")]
EXACT_STEPS = [4, 8, 16, 32, 64, 128, 256]


def per_track(end_states, tracks):
    e = conventions.errors(end_states, tracks.reference_end_state)
    return dict(radial_um=e["radial"], dx_um=e["x"], dy_um=e["y"], dtx=e["slope in x"],
                dty=e["slope in y"], p_gev=momentum_gev(tracks.start_state[:, 4]),
                q=np.sign(tracks.start_state[:, 4]).astype(np.int8),
                track_id=np.arange(len(end_states)), event=tracks.event,
                particle_in_event=tracks.particle_in_event)


def row(method, steps, seed, key, state, round_number, saved):
    r, p = saved["radial_um"], saved["p_gev"]
    out = dict(method=method, N=steps, seed=seed, run_key=key, state=state,
               round=round_number, median_um=np.median(r),
               p68_um=np.quantile(r, 0.68), p95_um=np.quantile(r, 0.95),
               p99_um=np.quantile(r, 0.99), max_um=r.max())
    for (band, mask) in conventions.momentum_bands(p):
        out["median_um_" + band.replace(" ", "_")] = np.median(r[mask])
    return out


def main():
    store = Store(STORE)
    tracks = load_tracks(store, TRACKS).split(SPLIT)
    os.makedirs(os.path.join(HERE, "per_track"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "analysis"), exist_ok=True)
    rows = []
    for steps, seed, key in RUNS:
        folder = RunFolder(store, key)
        if not os.path.isfile(folder.path("state.json")):
            print("%s (%d steps): not started, skipped" % (key, steps), flush=True)
            continue
        state = folder.state()
        if state["state"] not in ("plateaued", "at its cap"):
            print("%s (%d steps): %s after %d rounds, skipped"
                  % (key, steps, state["state"], state["rounds_done"]), flush=True)
            continue
        round_number = state["rounds_done"]
        file = os.path.join(HERE, "per_track", "%d_%s.npz" % (steps, key))
        if not os.path.isfile(file):
            run = build_run(read_configuration(folder.path("configuration.yaml")), store,
                            folder.constants())
            run.network.load_state_dict(folder.weights_of_round(round_number))
            with torch.no_grad():
                whole = run.network.whole_track(tracks.start_state, run.layout)
            saved = per_track(whole.states_on_planes()[:, -1], tracks)
            np.savez_compressed(file, round=round_number, run_key=key, **saved)
        saved = np.load(file)
        rows.append(row("network", steps, seed, key, state["state"], round_number, saved))
        print("%s (%d steps, seed %d): radial median %.4g um" % (key, steps, seed,
              rows[-1]["median_um"]), flush=True)
    for steps in EXACT_STEPS:
        file = os.path.join(HERE, "per_track", "%d_exact.npz" % steps)
        if not os.path.isfile(file):
            states, _, description = load_exact_states(store, TRACKS, SPLIT, steps, STAGES)
            saved = per_track(states[:, -1], tracks)
            np.savez_compressed(file, key_of_content=description["key_of_content"], **saved)
        saved = np.load(file)
        rows.append(row("exact", steps, "", "", "", "", saved))
        print("exact %d steps: radial median %.4g um" % (steps, rows[-1]["median_um"]),
              flush=True)
    with open(os.path.join(HERE, "analysis", "summary.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("%.6g" % v if isinstance(v, (float, np.floating)) else v)
                             for k, v in r.items()})


if __name__ == "__main__":
    main()
