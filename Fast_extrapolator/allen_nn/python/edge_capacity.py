"""Can a network fit the corner at all? Full-batch L-BFGS on 1,000 real corner training tracks (|y at 5 m| >
700 mm, stage-3 data), widths 64 and 256 (2 hidden tanh layers), squared loss in scaled units, two targets:

    kinked   reference end - 12 Nystrom steps          (the target of the tool)
    smooth   reference end - straight line from s0      (no field reads, so no kinks from cell faces)

The training error after each block of iterations shows whether the network reaches a floor, and whether the
floor comes from the kinks (kinked target) or from capacity (both). Reported as the rms of the radial error
over the rms of the radial target (relative), and in um, on the 1,000 training tracks and on the 859 corner
validation tracks.

    TE python: python allen_nn/python/edge_capacity.py   -> results/edge_capacity.txt, figures/edge_cases/i_capacity.png
"""
from __future__ import annotations

import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)
plt.rcParams.update({"font.size": 17, "legend.fontsize": 14})
STORE = "/data/bfys/gscriven/fast_extrapolator_store/stage_3_corner/data"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Z0, Z1 = 2648.2, 7826.0


def load(name):
    f = lambda a: np.fromfile(os.path.join(STORE, name, a + ".f64"))  # noqa: E731
    s = f("start_state").reshape(-1, 5)
    return s, f("reference_end_state").reshape(-1, 5)[:, :4], f("start_nystrom_12").reshape(-1, 4), f("abs_y_at_5m")


def straight(s):
    L = Z1 - Z0
    return np.stack([s[:, 0] + L * s[:, 2], s[:, 1] + L * s[:, 3], s[:, 2], s[:, 3]], 1)


def net(width, seed=1):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(5, width), torch.nn.Tanh(), torch.nn.Linear(width, width), torch.nn.Tanh(),
                               torch.nn.Linear(width, 4)).double()


def main():
    s, ref, st12, y5 = load("corner_training")
    real = 9791  # the first rows are the real tracks
    rng = np.random.default_rng(3)
    pick = rng.choice(np.where(y5[:real] > 700)[0], 1000, replace=False)
    sv, refv, st12v, y5v = load("corner_validation")
    mv = y5v > 700
    sv, refv, st12v = sv[mv], refv[mv], st12v[mv]
    lines, curves = [], {}
    mu, sd = s[pick].mean(0), s[pick].std(0)
    for tname, start, startv in (("kinked (reference - 12 steps)", st12[pick], st12v), ("smooth (reference - straight line)", straight(s[pick]), straight(sv))):
        tgt, tgtv = ref[pick] - start, refv - startv
        tm, ts = tgt.mean(0), tgt.std(0)
        x = torch.tensor((s[pick] - mu) / sd)
        y = torch.tensor((tgt - tm) / ts)
        xv = torch.tensor((sv - mu) / sd)
        rms_t = np.sqrt(np.mean(np.sum(tgt[:, :2] ** 2, 1)))
        for width in (64, 256):
            m = net(width)
            hist = []
            t0 = time.time()
            for block in range(12):
                opt = torch.optim.LBFGS(m.parameters(), max_iter=500, history_size=100, tolerance_grad=1e-15,
                                        tolerance_change=1e-18, line_search_fn="strong_wolfe")

                def closure():
                    opt.zero_grad()
                    v = ((m(x) - y) ** 2).mean()
                    v.backward()
                    return v
                opt.step(closure)
                with torch.no_grad():
                    pr = m(x).numpy() * ts + tm
                    prv = m(xv).numpy() * ts + tm
                rt = np.hypot(*(pr - tgt)[:, :2].T) * 1e3
                rv = np.hypot(*(prv - tgtv)[:, :2].T) * 1e3
                hist.append(((block + 1) * 500, np.sqrt(np.mean(rt ** 2)), np.median(rt), np.median(rv), np.percentile(rv, 99)))
            curves[(tname, width)] = np.array(hist)
            h = hist[-1]
            lines.append("| %s | 2x%d | %.3g | %.3g | %.2f %% | %.1f | %.0f | %.0f | %.0f s |" % (
                tname, width, rms_t * 1e3, h[1], 100 * 1e-3 * h[1] / rms_t, h[2], h[3], h[4], time.time() - t0))
            print(lines[-1], flush=True)
    head = ["1,000 real corner training tracks (|y at 5 m| > 700 mm), 6,000 L-BFGS iterations; validation: 859 corner validation tracks.",
            "| target | net | rms of the radial target (um) | training rms error (um) | relative (error rms / target rms) | training median (um) | validation median (um) | validation 99 % (um) | time |",
            "|---|---|---|---|---|---|---|---|---|"]
    text = "\n".join(head + lines)
    open(os.path.join(HERE, "results", "edge_capacity.txt"), "w").write(text + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(16.64, 5.6))
    for (tname, width), h in curves.items():
        ls = "-" if width == 256 else "--"
        col = "#d62728" if tname.startswith("kinked") else "#1f77b4"
        axes[0].semilogy(h[:, 0], h[:, 2], ls, color=col, lw=2, label="%s, 2x%d" % (tname.split(" (")[0], width))
        axes[1].semilogy(h[:, 0], h[:, 3], ls, color=col, lw=2, label="%s, 2x%d" % (tname.split(" (")[0], width))
    axes[0].set_title("training tracks (1,000): median radial error", fontsize=15)
    axes[1].set_title("corner validation tracks (859): median radial error", fontsize=15)
    for ax in axes:
        ax.set_xlabel("L-BFGS iterations")
        ax.set_ylabel("um")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "edge_cases", "i_capacity.png"), dpi=100)
    print(text)


if __name__ == "__main__":
    main()
