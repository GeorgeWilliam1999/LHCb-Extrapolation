"""Shared pieces of the high-momentum study: the runs, the momentum bins, the
statistics, and the network carry of the test split.

Evaluation only. Reads the store; writes nothing to it. The code of the runs is
the cubic_map_standard branch (worktree /data/bfys/gscriven/worktrees/cubic_map_standard).
"""
from __future__ import annotations

import csv
import os
import re

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
CACHE = "/data/bfys/gscriven/rkpinn_analysis_cache/high_momentum_drop"
STORE = "/data/bfys/gscriven/rkpinn_store"
TRACKS_KEY = "5558be31abeb"
FIELD_MAP = "v8r1_up_cubic"

BINS = [("<3", 0.0, 3.0), ("3-8", 3.0, 8.0), ("8-20", 8.0, 20.0), ("20-35", 20.0, 35.0),
        ("35-50", 35.0, 50.0), ("50-80", 50.0, 80.0), (">80", 80.0, np.inf)]
BOOTSTRAPS = 1000
COMPONENTS = ("x", "y", "tx", "ty")
# positions in micrometres, slopes without unit
FACTORS = np.array([1e3, 1e3, 1.0, 1.0])

# The cubic runs of experiments/do_the_headline_results_hold_on_the_cubic_map,
# analysis/results/test_scores.csv on cubic_map_standard @ bc936802.
RUNS = {
    "straight line, per-track scale, Broyden": [
        "4a2ce9cd7133", "3ab59d0cd0ad", "e0d045abcb63", "3a96648cde9e", "713f38afa7a3"],
    "straight line, per-track scale, L-BFGS": [
        "400182ba3233", "570b4813d0f9", "204ebe10b50d", "9730fcd6c859", "471efb0f5454"],
    "straight line, global scale, L-BFGS": [
        "2382b5d314a5", "9cb1b261cf92", "68e0a47804fc", "fd66c823715a", "67bae3fce343"],
    "direct states, L-BFGS": [
        "29510f525130", "3a9b83527a38", "d362eee5da3e", "0036186e5958", "e090a6a7f865"],
    "physics layer, L-BFGS": [
        "a8a4083032fd", "3a0f806cb6b2", "ad4a7be64235", "4504dcb05fb9", "cdd676e19320"],
}


def bin_of(momentum):
    out = np.full(len(momentum), "", dtype=object)
    for name, low, high in BINS:
        out[(momentum >= low) & (momentum < high)] = name
    return out


def write_rows(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_band(values, statistic, rng, number=BOOTSTRAPS):
    """The statistic and its 16th and 84th percentiles over bootstrap resamples."""
    values = np.asarray(values)
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    picks = rng.integers(0, len(values), size=(number, len(values)))
    resampled = statistic(values[picks], axis=1)
    low, high = np.quantile(resampled, [0.16, 0.84])
    return float(statistic(values)), float(low), float(high)


def p95(values, axis=None):
    return np.quantile(values, 0.95, axis=axis)


def round_of_the_test_report(folder):
    """The round of the run's existing test report (round_NNNN_at_<commit>)."""
    names = sorted(os.listdir(os.path.join(folder, "reports")))
    rounds = [int(m.group(1)) for n in names
              for m in [re.match(r"round_(\d{4})_at_", n)] if m]
    if not rounds:
        raise ValueError("no test report in %s" % folder)
    return max(rounds)


def load_run(key):
    """The run, its network with the weights of the round of its test report."""
    from rkpinn.run_record.configuration import read_configuration
    from rkpinn.run_record.store import Store
    from rkpinn.training.checkpoints import RunFolder
    from rkpinn.training.round_trainer import build_run
    store = Store(STORE)
    folder = RunFolder(store, key)
    configuration = read_configuration(folder.path("configuration.yaml"))
    run = build_run(configuration, store, folder.constants())
    round_number = round_of_the_test_report(folder.path())
    run.network.load_state_dict(folder.weights_of_round(round_number))
    return run, round_number


def carried_end_states(key, dtype=torch.float64):
    """The predicted end states of the test tracks, shape (n, 5), cached."""
    tag = "" if dtype == torch.float64 else "_float32"
    path = os.path.join(CACHE, "end_states_%s%s.npz" % (key, tag))
    if os.path.isfile(path):
        with np.load(path) as loaded:
            return loaded["end"], int(loaded["round"])
    run, round_number = load_run(key)
    test = run.tracks.split("test")
    with torch.no_grad():
        whole = run.network.whole_track(test.start_state, run.layout)
    end = whole.states_on_planes()[:, -1]
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, end=end, round=round_number)
    return end, round_number
