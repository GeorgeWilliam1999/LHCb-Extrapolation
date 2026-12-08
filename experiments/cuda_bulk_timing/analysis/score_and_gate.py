"""Score every GPU kernel and check it against the CPU program.

For each line of the method list (label=...):
  error       endpoint error e = x-y distance from the RK6 benchmark, in um,
              of the GPU end states and of the original CPU end states
  gate        the GPU end states against the CPU end states, track by track

Gate (float on both sides, so the two differ by rounding only; one float step
at |x| = 1 m is 0.06 um):
  pass when 99 % of the tracks agree within 0.5 um and the median and 95 % of
  e agree within 1 % (or within 0.1 um, two float steps at 1 m, for the
  methods whose error is near the float rounding itself). The LHCb copies run
  in double inside on both sides (only the states are float), so the same gate
  holds; with float=1 they run in float on the GPU and only the median and
  95 % are compared, within 5 %.

Lines with timing_only=1 (the trilinear read) are timed, not scored.

    python score_and_gate.py --list LIST --runs DIR --cpu DIR --reference FILE --field-map NAME --out CSV
"""
import argparse
import csv
import os

import numpy as np


def read_list(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(dict(w.split("=", 1) for w in line.split()))
    return rows


def states(path):
    return np.fromfile(path, dtype=np.float64).reshape(-1, 5)


def error_um(end, ref):
    return np.hypot(end[:, 0] - ref[:, 0], end[:, 1] - ref[:, 1]) * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--runs", required=True, help="folder with <label>.gpu.f64")
    ap.add_argument("--cpu", required=True, help="folder with <label>.cpu.f64 (the original CPU program)")
    ap.add_argument("--reference", required=True, help="RK6 end states of the test tracks, rows of 5 float64")
    ap.add_argument("--out", required=True)
    ap.add_argument("--field-map", required=True, help="the map this run used, e.g. cubic_v8r1_up or hlt_trilinear_v8r1_up; written on every row")
    a = ap.parse_args()
    ref = states(a.reference)
    out = []
    for m in read_list(a.list):
        lab = m["label"]
        row = dict(field_map=a.field_map, label=lab, model=m.get("model", lab), group=m.get("group", ""), setting=m.get("setting", "").replace("_", " "),
                   method=m["method"], reader=m.get("reader", "cubic"))
        if m.get("timing_only") == "1":
            row["gate"] = "timing only"
            out.append(row)
            continue
        g = os.path.join(a.runs, lab + ".gpu.f64")
        c = os.path.join(a.cpu, m.get("cpu_label", lab) + ".cpu.f64")
        if not os.path.exists(g):
            row["gate"] = "no GPU result"
            out.append(row)
            continue
        G = states(g)
        eg = error_um(G, ref[: len(G)])
        finite = np.isfinite(eg)
        row.update(gpu_median_um=np.median(eg[finite]), gpu_p95_um=np.percentile(eg[finite], 95),
                   gpu_nonfinite=int((~finite).sum()))
        if os.path.exists(c):
            C = states(c)
            ec = error_um(C, ref[: len(C)])
            d = np.hypot(G[:, 0] - C[:, 0], G[:, 1] - C[:, 1]) * 1000.0
            row.update(cpu_median_um=np.median(ec), cpu_p95_um=np.percentile(ec, 95),
                       diff_p99_um=np.percentile(d, 99), diff_max_um=d.max())
            double_cpu = m["method"].startswith(("rec_step", "rec_cash_karp")) and "float=1" in m["method"]
            tol = 0.05 if double_cpu else 0.01

            def close(x, y):
                return abs(x - y) <= max(tol * abs(y), 0.1)

            ok = close(row["gpu_median_um"], row["cpu_median_um"]) and close(row["gpu_p95_um"], row["cpu_p95_um"])
            if not double_cpu:
                ok = ok and row["diff_p99_um"] <= 0.5
            ok = ok and row["gpu_nonfinite"] == 0
            row["gate"] = "pass" if ok else "FAIL"
        else:
            row["gate"] = "no CPU result"
        out.append(row)
    keys = ["field_map", "label", "model", "group", "setting", "method", "reader", "gate", "gpu_median_um", "gpu_p95_um",
            "cpu_median_um", "cpu_p95_um", "diff_p99_um", "diff_max_um", "gpu_nonfinite"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{r[k]:.6g}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})
    for r in out:
        print(f"{r['label']:34s} {r['gate']:12s} "
              + " ".join(f"{k}={r[k]:.4g}" for k in ("gpu_median_um", "cpu_median_um", "diff_p99_um") if k in r))


if __name__ == "__main__":
    main()
