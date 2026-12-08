"""The plots and the summary table of the GPU bulk timing.

Inputs: the method list, timing.csv and kernels.csv of the GPU job, the scores
(score_and_gate.py) and the CPU study (points_i3_compact.csv).

For each model the reported time is the fastest form (unrolled or rolled
network) and the fastest block size, at the largest batch.

  1_accuracy_against_gpu_time.png     median error against ns per track
  2_time_against_batch_size.png       ns per track against N, one line per model
  3_gpu_against_cpu.png               GPU ns per track against CPU us per track
  4_cubic_against_trilinear.png       the share of the field read
  summary.csv                         one row per model

    python make_plots.py --list LIST --job DIR --scores CSV --cpu-points CSV --field-map NAME --out DIR [--main-reader linear]

On the HLT map every line reads the field trilinearly: pass --main-reader linear.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# families: colour (validated palette) and marker; classical methods are grey,
# told apart by marker and label
FAMILY = {
    "f1": ("Network 1: chained correction", "#00939E", "o"),
    "f1g": ("Network 1: chained correction", "#00939E", "o"),
    "f1st": ("Network 1: chained correction", "#00939E", "o"),
    "f1lb": ("Network 1: chained correction", "#00939E", "o"),
    "f1sweep": ("Network 1: chained correction", "#00939E", "o"),
    "f2": ("Network 2: line + one call", "#257548", "s"),
    "f3": ("Network 3: K Nystrom steps + one call", "#1A5293", "D"),
    "f4": ("Network 4: path network", "#B5651D", "^"),
}
CLASSICAL = {
    "lhcb": ("LHCb adaptive Nystrom", "v"),
    "ck": ("Cash-Karp", "<"),
    "nys": ("Fixed Nystrom steps", ">"),
    "rk4": ("Fixed RK4 steps", "x"),
    "poly": ("Line + polynomial", "P"),
    "f3poly": ("K steps + polynomial", "*"),
    "hlt1": ("HLT1 parametrised step", "X"),
}
GREY = "#6E6E6E"


def read_list(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(dict(w.split("=", 1) for w in line.split()))
    return pd.DataFrame(rows)


def style(group):
    if group in FAMILY:
        name, colour, marker = FAMILY[group]
        return name, colour, marker
    name, marker = CLASSICAL.get(group, (group, "."))
    return name, GREY, marker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--cpu-points", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--field-map", required=True, help="the map of this run; shown in every title and written in summary.csv")
    ap.add_argument("--main-reader", default="cubic", help="the reader of the scored lines: cubic (cubic-map run) or linear (HLT-map run)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    lst = read_list(a.list)
    for k in ("model", "group", "setting", "reader", "timing_only", "trained_on"):
        if k not in lst:
            lst[k] = np.nan
    lst["model"] = lst["model"].fillna(lst["label"])
    lst["reader"] = lst["reader"].fillna("cubic")
    lst["setting"] = lst["setting"].astype(str).str.replace("_", " ")
    # a network trained on another map than the cubic one gets its own label
    lin = lst["trained_on"].astype(str) == "linear"
    lst.loc[lin, "setting"] = lst.loc[lin, "setting"] + " (lin-trained)"
    main = a.main_reader
    other = "linear" if main == "cubic" else "cubic"
    t = pd.read_csv(os.path.join(a.job, "timing.csv")).merge(
        lst[["label", "model", "group", "setting"]], on="label")
    kern = pd.read_csv(os.path.join(a.job, "kernels.csv"))
    sc = pd.read_csv(a.scores)
    cpu = pd.read_csv(a.cpu_points).drop_duplicates(["group", "setting"])
    big = t["batch"].max()

    # fastest form and block per model and reader, at the largest batch
    at_big = t[t["batch"] == big].sort_values("ns_per_track")
    best = at_big.groupby(["model", "reader"], as_index=False).first()
    cubic = best[best["reader"] == main].copy()
    linear = best[best["reader"] == other][["model", "ns_per_track"]].rename(
        columns={"ns_per_track": "ns_trilinear" if other == "linear" else "ns_cubic"})
    s = sc[sc["reader"] == main].drop_duplicates("model")[
        ["model", "gate", "gpu_median_um", "gpu_p95_um", "cpu_median_um", "cpu_p95_um"]]
    summ = cubic.merge(s, on="model", how="left").merge(linear, on="model", how="left")
    summ = summ.merge(cpu[["group", "setting", "time_us", "median_um"]].rename(
        columns={"time_us": "cpu_us_one_track", "median_um": "cpu_table_median_um"}),
        on=["group", "setting"], how="left")
    summ = summ.merge(kern[["label", "registers", "local_bytes"]], on="label", how="left")
    summ = summ.rename(columns={"label": "fastest_form", "block": "best_block"})
    cols = ["model", "group", "setting", "gate", "gpu_median_um", "gpu_p95_um", "ns_per_track", "tracks_per_s",
            "best_block", "fastest_form", "registers", "local_bytes", "ns_trilinear", "cpu_us_one_track",
            "cpu_median_um", "cpu_table_median_um"]
    summ = summ[[c for c in cols if c in summ]].sort_values(["group", "ns_per_track"])
    summ.insert(0, "field_map", a.field_map)
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False, float_format="%.5g")

    # 1: accuracy against GPU time per track
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    seen = set()
    for _, r in summ.iterrows():
        if not np.isfinite(r.get("gpu_median_um", np.nan)):
            continue
        name, colour, marker = style(r["group"])
        ax.scatter(r["ns_per_track"], r["gpu_median_um"], s=55, c=colour, marker=marker,
                   edgecolors="white", linewidths=1.2, zorder=3, label=None if name in seen else name)
        seen.add(name)
        ax.annotate(str(r["setting"]), (r["ns_per_track"], r["gpu_median_um"]), textcoords="offset points",
                    xytext=(5, 4), fontsize=7, color="#333333")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"GPU time per track at N = {big:,} tracks (ns), NVIDIA L40S, float")
    ax.set_ylabel("Median endpoint error e (µm), against RK6")
    ax.set_title("Accuracy against GPU time per track, every model" + f"\nfield map: {a.field_map}")
    ax.grid(True, which="major", color="#E3E3E3", linewidth=0.8)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "1_accuracy_against_gpu_time.png"), dpi=200)
    plt.close(fig)

    # 2: time per track against batch size (best block per batch, cubic)
    tc = t.merge(lst[["label", "reader"]].rename(columns={"reader": "r"}), on="label")
    tc = tc[tc["r"] == main]
    per = tc.sort_values("ns_per_track").groupby(["model", "batch"], as_index=False).first()
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    for model, g in per.groupby("model"):
        g = g.sort_values("batch")
        name, colour, marker = style(g["group"].iloc[0])
        ax.plot(g["batch"], g["ns_per_track"], color=colour, linewidth=1.5, marker=marker, markersize=5, alpha=0.9)
        ax.annotate(str(g["setting"].iloc[-1]), (g["batch"].iloc[-1], g["ns_per_track"].iloc[-1]),
                    textcoords="offset points", xytext=(4, 0), fontsize=6.5, color="#333333", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Batch size N (tracks per launch)")
    ax.set_ylabel("GPU time per track (ns)")
    ax.set_title("Time per track against batch size: where the GPU is full" + f"\nfield map: {a.field_map}")
    ax.grid(True, which="major", color="#E3E3E3", linewidth=0.8)
    handles = [plt.Line2D([], [], color=c, marker=m, label=n) for n, c, m in
               {style(g): None for g in per["group"].unique()}]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "2_time_against_batch_size.png"), dpi=200)
    plt.close(fig)

    # 3: GPU against CPU
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    seen = set()
    for _, r in summ.dropna(subset=["cpu_us_one_track"]).iterrows():
        name, colour, marker = style(r["group"])
        ax.scatter(r["cpu_us_one_track"] * 1000, r["ns_per_track"], s=50, c=colour, marker=marker,
                   edgecolors="white", linewidths=1.2, zorder=3, label=None if name in seen else name)
        seen.add(name)
        ax.annotate(str(r["setting"]), (r["cpu_us_one_track"] * 1000, r["ns_per_track"]),
                    textcoords="offset points", xytext=(5, 3), fontsize=7, color="#333333")
    lim = np.array([50, 2e6])
    for f, txt in ((10, "10x"), (100, "100x"), (1000, "1000x")):
        ax.plot(lim, lim / f, color="#BBBBBB", linewidth=0.8, linestyle="--", zorder=1)
        ax.annotate(txt, (lim[1] * 0.6, lim[1] * 0.6 / f), fontsize=7, color="#888888")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("CPU time, one track per call, one core, stbc-i3 (ns)")
    ax.set_ylabel(f"GPU time per track at N = {big:,} (ns)")
    ax.set_title("GPU cost against CPU cost per track (a ratio of costs, not a like-for-like speed-up)" + f"\nfield map: {a.field_map}")
    ax.grid(True, which="major", color="#E3E3E3", linewidth=0.8)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "3_gpu_against_cpu.png"), dpi=200)
    plt.close(fig)

    # 4: cubic against trilinear read
    both = summ.dropna(subset=["ns_trilinear"]).sort_values("ns_per_track") if "ns_trilinear" in summ else summ.iloc[:0]
    if len(both):
        fig, ax = plt.subplots(figsize=(9, 0.35 * len(both) + 1.6))
        y = np.arange(len(both))
        ax.barh(y + 0.2, both["ns_per_track"], height=0.38, color="#1A5293", label="cubic read (project standard)")
        ax.barh(y - 0.2, both["ns_trilinear"], height=0.38, color="#9DB7D9", label="trilinear read (time only)")
        ax.set_yticks(y, [f"{style(g)[0].split(':')[0]} {s}" for g, s in zip(both["group"], both["setting"])],
                      fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel(f"GPU time per track at N = {big:,} (ns)")
        ax.set_title("Cost of the field read: cubic against trilinear" + f"\nrun: {a.field_map}")
        ax.legend(fontsize=8, frameon=False)
        ax.grid(True, axis="x", color="#E3E3E3", linewidth=0.8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "4_cubic_against_trilinear.png"), dpi=200)
        plt.close(fig)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
