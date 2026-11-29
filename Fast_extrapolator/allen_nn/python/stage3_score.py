"""Stage 3 against the earlier candidates, no ARKN fallback anywhere: the main network (K=12 2x64), the
48-step corner rule, the corner networks in place of the 48 steps (abs(y) at 5 m > 700 mm), the
tail-weighted networks everywhere, plain Nystrom 48 and the ARKN. Radial end-point error (um).

    python allen_nn/python/stage3_score.py validation|test   -> results/stage3_<split>.csv / .txt
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_tools as an  # noqa: E402
import fallback_validation as fv  # noqa: E402

NOFB = ":fallback=1e30"
W = lambda n: "tool:" + os.path.join(an.WEIGHTS, n + ".json")  # noqa: E731


def radial(e, r):
    return np.hypot(e[:, 0] - r[:, 0], e[:, 1] - r[:, 1]) * 1e3


def main():
    split = sys.argv[1]
    s, ref, p = fv.validation_tracks() if split == "validation" else an.test_tracks()
    y5 = np.abs(s[:, 1] + s[:, 3] * (5000 - an.Z0))
    corner = y5 > 700
    res = {}

    def run(spec):
        e, _, c = an.run(spec, s, an.Z0, an.Z1)
        return radial(e, ref), c[:, 0].astype(float), (c[:, 3] == 1)

    res["ARKN"] = run("arkn")
    res["main network K=12 2x64, no fallback"] = run(W("linear_nystrom_12_2x64") + NOFB)
    res["main network + 48 plain steps above 700 mm (rule)"] = run(W("linear_nystrom_12_2x64_rule48"))
    res["plain Nystrom 48 everywhere"] = run("nystrom:48")
    main_r, main_reads, main_fb = res["main network K=12 2x64, no fallback"]
    for wd in (64, 32):
        cr, creads, cfb = run(W("stage3_corner_12_2x%d" % wd) + NOFB)
        res["main network + corner network 2x%d above 700 mm" % wd] = (
            np.where(corner, cr, main_r), np.where(corner, creads, main_reads), np.where(corner, cfb, main_fb))
        res["tail-weighted network 2x%d everywhere" % wd] = run(W("stage3_tailw_12_2x%d" % wd) + NOFB)
    rows, lines = [], ["%s tracks: %d, of which abs(y) at 5 m > 700 mm: %d. No ARKN fallback (fell back = outside the box)." % (
        split, len(s), corner.sum())]
    lines.append("| method | median | 95 % | 99 % | 99.9 % | largest | > 1 mm | corner median | corner 99 % | corner largest | reads | ARKN calls |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, (r, reads, fb) in res.items():
        row = dict(method=name, median=np.median(r), p95=np.percentile(r, 95), p99=np.percentile(r, 99),
                   p999=np.percentile(r, 99.9), largest=r.max(), over_1mm=int((r > 1000).sum()),
                   corner_median=np.median(r[corner]), corner_p99=np.percentile(r[corner], 99),
                   corner_largest=r[corner].max(), reads=reads.mean(), arkn_calls=int(fb.sum()))
        rows.append(row)
        lines.append("| %s | %.2f | %.1f | %.0f | %.0f | %.0f | %d | %.1f | %.0f | %.0f | %.1f | %d |" % tuple(
            [name] + [row[k] for k in list(row)[1:]]))
    with open(os.path.join(an.FOLDER, "results", "stage3_%s.csv" % split), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    text = "\n".join(lines)
    open(os.path.join(an.FOLDER, "results", "stage3_%s.txt" % split), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
