"""T1: float64 against float32 for two per-track straight-line runs
(Broyden seed 1 4a2ce9cd7133, L-BFGS seed 1 400182ba3233), 64 x 2, test split.

The package evaluates in float64 throughout. Three variants, by patching the
network instance in this script (the package is not changed):
  float64             the package as it is (reproduces T0)
  float32 network     the body (the layers) in float32: inputs cast to float32,
                      raw outputs cast back; the physics stays in float64
  float32 throughout  as above, and the states the network emits, the end state
                      of every step and the start state rounded to float32
                      (storage precision of a float32 chain); the rates and the
                      per-track scale are evaluated on those rounded states

Writes results/t1_per_track.csv, results/t1_per_bin.csv, figures/t1_float32.png
"""
from __future__ import annotations

import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BINS, CACHE, FIGURES, RESULTS, bin_of, bootstrap_band,  # noqa: E402
                    load_run, write_rows)

RUNS_OF_T1 = {"4a2ce9cd7133": "per-track scale, Broyden, seed 1",
              "400182ba3233": "per-track scale, L-BFGS, seed 1"}
VARIANTS = ("float64", "float32 network", "float32 throughout")
ROWS = 8192


def to32(t):
    return t.to(torch.float32).to(torch.float64)


def patched(net, variant):
    if variant == "float64":
        return net
    import copy
    body32 = copy.deepcopy(net.body).to(torch.float32)

    def raw(self, states, start_planes_mm):
        inputs = torch.cat([states / self.scale_of_inputs,
                            self.start_plane_as_input(start_planes_mm)[:, None]], dim=1)
        return body32(inputs.to(torch.float32)).to(torch.float64).reshape(
            -1, self.number_of_outputs, 4)

    net.raw = types.MethodType(raw, net)
    if variant == "float32 throughout":
        original_forward = type(net).forward

        def forward(self, states, start_planes_mm):
            return to32(original_forward(self, states, start_planes_mm))

        net.forward = types.MethodType(forward, net)
    return net


def carry(net, layout, start, variant):
    current = np.asarray(start, dtype=np.float64).copy()
    if variant == "float32 throughout":
        current = current.astype(np.float32).astype(np.float64)
    h = float(net.step_length_mm)
    with torch.no_grad():
        for k in range(layout.number_of_steps):
            z = layout.first_plane_mm + k * h
            ends = np.empty((len(current), 4))
            for i in range(0, len(current), ROWS):
                st = torch.as_tensor(current[i:i + ROWS])
                pl = torch.full((len(st),), z, dtype=torch.float64)
                ends[i:i + ROWS] = net.predict(st, pl).end_states[:, 0].numpy()
            if variant == "float32 throughout":
                ends = ends.astype(np.float32).astype(np.float64)
            current = np.concatenate([ends, current[:, 4:5]], axis=1)
    return current


def main():
    torch.set_num_threads(4)
    rng = np.random.default_rng(3)
    per_track, per_bin = [], []
    for key, label in RUNS_OF_T1.items():
        for variant in VARIANTS:
            path = os.path.join(CACHE, "t1_%s_%s.npz" % (key, variant.replace(" ", "_")))
            run, _ = load_run(key)
            test = run.tracks.split("test")
            if os.path.isfile(path):
                end = np.load(path)["end"]
            else:
                end = carry(patched(run.network, variant), run.layout, test.start_state, variant)
                np.savez(path, end=end)
            ref = np.asarray(test.reference_states_on_planes)[:, -1]
            p = np.asarray(test.momentum_gev)
            bins = bin_of(p)
            d = (end[:, :2] - ref[:, :2]) * 1e3
            radial = np.hypot(d[:, 0], d[:, 1])
            print("%s %s: radial median %.4f um" % (key, variant, np.median(radial)), flush=True)
            for t in range(len(p)):
                per_track.append(dict(run_key=key, variant=variant, track=t, p_gev=float(p[t]),
                                      dx_um=d[t, 0], dy_um=d[t, 1], radial_um=radial[t]))
            for name, _, _ in BINS:
                m = bins == name
                for quantity, v in (("x", np.abs(d[:, 0])), ("y", np.abs(d[:, 1])),
                                    ("radial", radial)):
                    med, lo, hi = bootstrap_band(v[m], np.median, rng)
                    per_bin.append(dict(run_key=key, run=label, variant=variant, p_bin=name,
                                        quantity=quantity, number_of_tracks=int(m.sum()),
                                        median_abs_um=med, p16=lo, p84=hi,
                                        p95_abs_um=float(np.quantile(v[m], 0.95))))
    write_rows(os.path.join(RESULTS, "t1_per_track.csv"), per_track)
    write_rows(os.path.join(RESULTS, "t1_per_bin.csv"), per_bin)
    figure(per_bin)


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, key in zip(axes, RUNS_OF_T1):
        for k, variant in enumerate(VARIANTS):
            s = [r for r in rows if r["run_key"] == key and r["variant"] == variant
                 and r["quantity"] == "radial"]
            v = np.array([r["median_abs_um"] for r in s])
            ax.errorbar(np.arange(len(s)) + 0.05 * (k - 1), v,
                        yerr=[v - np.array([r["p16"] for r in s]),
                              np.array([r["p84"] for r in s]) - v], marker="o",
                        label=variant, color="C%d" % k)
        ax.set_yscale("log")
        ax.set_xticks(range(len(BINS)), [b[0] for b in BINS])
        ax.set_xlabel("p bin (GeV)")
        ax.set_title("%s: median radial endpoint error (um)" % RUNS_OF_T1[key])
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "t1_float32.png"), dpi=130)


if __name__ == "__main__":
    main()
