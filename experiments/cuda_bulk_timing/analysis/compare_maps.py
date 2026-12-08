"""Plots of the HLT-map run, and its comparison with the cubic-map run.

Inputs: the two summary.csv tables (one per field map). Outputs:

  1_accuracy_against_gpu_time.png   HLT map: median error against ns per track;
                                     filled = trained on the cubic map,
                                     hollow = trained on the linear (trilinear) map
  5_hlt_against_cubic_map.png       per model: median error and ns per track
                                     on the cubic map and on the HLT map
  map_comparison.csv                the numbers of plot 5

    python compare_maps.py --hlt HLT_SUMMARY --cubic CUBIC_SUMMARY --out DIR
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_plots import style


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hlt", required=True)
    ap.add_argument("--cubic", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    h = pd.read_csv(a.hlt)
    c = pd.read_csv(a.cubic)
    fmap = h["field_map"].iloc[0]
    h["lin"] = h["setting"].astype(str).str.contains("lin-trained")

    # 1: accuracy against GPU time on the HLT map
    fig, ax = plt.subplots(figsize=(12, 6.6))
    seen = set()
    for _, r in h.iterrows():
        name, colour, marker = style(r["group"])
        face = "white" if r["lin"] else colour
        ax.scatter(r["ns_per_track"], r["gpu_median_um"], s=60, marker=marker, facecolors=face,
                   edgecolors=colour, linewidths=1.4, zorder=3, label=None if name in seen else name)
        seen.add(name)
        ax.annotate(str(r["setting"]).replace(" (lin-trained)", " L"), (r["ns_per_track"], r["gpu_median_um"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=6.5, color="#333333")
    ax.scatter([], [], s=60, marker="o", facecolors="white", edgecolors="#333333", label="hollow, label L: trained on the linear map")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("GPU time per track at N = 1,000,000 tracks (ns), NVIDIA L40S, float")
    ax.set_ylabel("Median endpoint error e (µm), against RK6 on the same map")
    ax.set_title(f"Accuracy against GPU time per track, every model\nfield map: {fmap} (trilinear read, as LHCb HLT1 and HLT2)")
    ax.grid(True, which="major", color="#E3E3E3", linewidth=0.8)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "1_accuracy_against_gpu_time.png"), dpi=200)
    plt.close(fig)

    # 5: the same model on the two maps (cubic-trained models and classical methods)
    hc = h[~h["lin"]].copy()
    m = c.merge(hc, on=["group", "setting"], suffixes=("_cubic", "_hlt"))
    m = m.sort_values(["group", "ns_per_track_cubic"])
    cols = ["group", "setting", "gpu_median_um_cubic", "gpu_median_um_hlt", "gpu_p95_um_cubic", "gpu_p95_um_hlt",
            "ns_per_track_cubic", "ns_per_track_hlt"]
    out = m[cols].copy()
    out["error_ratio_hlt_over_cubic"] = out["gpu_median_um_hlt"] / out["gpu_median_um_cubic"]
    out["time_ratio_cubic_over_hlt"] = out["ns_per_track_cubic"] / out["ns_per_track_hlt"]
    out.insert(0, "field_maps", "cubic_v8r1_up | hlt_trilinear_v8r1_up")
    out.to_csv(os.path.join(a.out, "map_comparison.csv"), index=False, float_format="%.5g")

    tag = {"f1g": " (global scale)", "f1lb": " (label-free)", "f1st": " (stages)"}
    labels = [f"{style(g)[0].split(':')[0]} {s}{tag.get(g, '')}" for g, s in zip(m["group"], m["setting"])]
    y = np.arange(len(m))
    fig, axs = plt.subplots(1, 2, figsize=(13, 0.3 * len(m) + 1.8), sharey=True)
    for ax, key, xl in ((axs[0], "gpu_median_um", "Median endpoint error (µm)"),
                        (axs[1], "ns_per_track", "GPU time per track at N = 1e6 (ns)")):
        ax.barh(y + 0.2, m[key + "_cubic"], height=0.38, color="#1A5293", label="cubic map (project standard)")
        ax.barh(y - 0.2, m[key + "_hlt"], height=0.38, color="#9DB7D9", label="HLT map (trilinear)")
        ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.grid(True, axis="x", color="#E3E3E3", linewidth=0.8)
    axs[0].set_yticks(y, labels, fontsize=7.5)
    axs[0].invert_yaxis()
    axs[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("The same model on two field maps: networks trained on the cubic map, and classical methods\n"
                 "field maps: cubic_v8r1_up against hlt_trilinear_v8r1_up; each scored against RK6 on its own map")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "5_hlt_against_cubic_map.png"), dpi=200)
    plt.close(fig)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
