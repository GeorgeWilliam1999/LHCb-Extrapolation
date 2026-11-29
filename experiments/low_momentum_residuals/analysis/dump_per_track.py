"""Write one per-track file per model into ../per_track/<short_name>.npz (keys: see residual_distributions.py).

Tracks: TEST split of track set 5558be31abeb (13,447 tracks), cubic map, 2648.2 -> 7826 mm.
Source: the compiled harness and exports of experiments/accuracy_vs_speed (read only).
Every compiled model is run again with `fx run`; network 4 alone reuses the stored Python end states.
Checks each test median against the stored scores. Writes only inside this experiment folder.

    python dump_per_track.py
"""
import os
import sys
import subprocess
import tempfile

import numpy as np

AV = "/data/bfys/gscriven/LHCb_Extrapolation_Project/experiments/accuracy_vs_speed"
FX = AV + "/build/stbc-i3/fx"
EXPORTS = AV + "/exports"
T = EXPORTS + "/tracks_cubic"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "per_track")
SCRATCH = os.path.join(HERE, "..", "scratch")
Z0, Z1 = 2648.2, 7826.0

S = np.fromfile(T + "/start_state.f64").reshape(-1, 5)
R = np.fromfile(T + "/reference_end_state.f64").reshape(-1, 5)
P = np.fromfile(T + "/momentum_gev.f64")
N = len(S)

# short name, label, group, fx method, precision, start ("cubic" or "cubic_at_2665"), known test median [um]
MODELS = [
    ("net1_chain_64x2", "Network 1: chained correction, 64 steps x 2 stages", "network",
     "chain:713f38afa7a3:fast_tanh=1", "float", "cubic", 0.726),
    ("net1_chain_256x2", "Network 1: chained correction, 256 steps x 2 stages", "network",
     "chain:df310a272e1a:fast_tanh=1", "float", "cubic", 0.251),
    ("net2_one_call_2x64", "Network 2: straight line + one call, 2x64", "network",
     "corrected:cubic_straight_line_2x64_r0196:fast_tanh=1", "float", "cubic", 4.42),
    ("net2_one_call_2x128", "Network 2: straight line + one call, 2x128", "network",
     "corrected:cubic_straight_line_2x128_r0186:fast_tanh=1", "float", "cubic", 3.23),
    ("net3_nystrom4_2x64", "Network 3: 4 Nystrom steps + one call, 2x64", "network",
     "corrected:cubic_nystrom_4_2x64_r0032:fast_tanh=1", "float", "cubic", 4.96),
    ("net3_nystrom8_2x64", "Network 3: 8 Nystrom steps + one call, 2x64", "network",
     "corrected:cubic_nystrom_8_2x64_r0004:fast_tanh=1", "float", "cubic", 2.60),
    ("net3_nystrom12_2x64", "Network 3: 12 Nystrom steps + one call, 2x64", "network",
     "corrected:cubic_nystrom_12_2x64_r0043:fast_tanh=1", "float", "cubic", 1.73),
    ("net4_path_alone", "Network 4: label-free path network, alone", "network",
     None, "double", "cubic", 523.5),
    ("nystrom_12", "Fixed Nystrom, 12 steps", "no network", "nystrom:12", "float", "cubic", 8.51),
    ("nystrom_19", "Fixed Nystrom, 19 steps", "no network", "nystrom:19", "float", "cubic", 1.69),
    ("poly_deg9", "Straight line + degree-9 polynomial", "no network",
     "corrected:cubic_straight_line_polynomial_9", "float", "cubic", 4.35),
    ("lhcb_adaptive_tol5", "LHCb adaptive Nystrom, tolerance 5 um", "no network",
     "rec_step:tolerance=0.005:jacobian=0", "double", "cubic", 3.21),
    ("hlt1_parametrised", "HLT1 parametrised step", "no network", "allen_utt", "float", "cubic_at_2665", 63.7),
]


def fx_run(method, states_file, z0, reader, precision, z1=Z1):
    with tempfile.TemporaryDirectory(dir=SCRATCH) as w:
        subprocess.run([FX, "run", "method=" + method, "precision=" + precision, "map=v8r1_up", "reader=" + reader,
                        "states=" + states_file, "z0=%r" % z0, "z1=%r" % z1, "out=" + w + "/o.f64",
                        "counts=" + w + "/c.i64", "exports=" + EXPORTS], check=True)
        return np.fromfile(w + "/o.f64").reshape(-1, 5)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(SCRATCH, exist_ok=True)
    at2665 = os.path.join(SCRATCH, "start_state_cubic_at_2665.f64")
    # as in accuracy_vs_speed/scripts/score.py: RK4 64 steps 2648.2 -> 2665 mm on the cubic map, double, not timed
    fx_run("rk4:64", T + "/start_state.f64", Z0, "cubic", "double", z1=2665.0).tofile(at2665)
    only = sys.argv[1:]
    for short, label, group, method, prec, start, known in MODELS:
        if only and short not in only:
            continue
        if method is None:
            fin = np.fromfile(AV + "/scratch/family4_python_end_states_sweeps0.f64").reshape(N, 5)
        elif start == "cubic_at_2665":
            fin = fx_run(method, at2665, 2665.0, "allen", prec)
        else:
            fin = fx_run(method, T + "/start_state.f64", Z0, "cubic", prec)
        med = np.median(np.hypot(fin[:, 0] - R[:, 0], fin[:, 1] - R[:, 1])) * 1e3
        np.savez(os.path.join(OUT, short + ".npz"), name=label, group=group, z0_mm=Z0, start=S, p_gev=P,
                 pred_end=fin[:, :4], ref_end=R[:, :4])
        flag = "ok" if abs(med - known) <= max(0.01, 0.005 * known) else "MISMATCH"
        print("%-22s median %9.4f um  known %8.3f  %s  finite %d" % (short, med, known, flag, np.isfinite(fin).all(1).sum()),
              flush=True)


if __name__ == "__main__":
    main()
