# How fast is each extrapolation model on a GPU, over many tracks at once?

Plan (approved 3 Dec 2026): https://claude.ai/artifact/4QEkPD9vN31pyetDfo9Zta

## Question

The CPU study "accuracy against speed" (26 Nov 2026, stbc-i3) timed every model
one track per call on one core. A trigger runs many tracks per launch on a GPU.
This experiment times each model as its own CUDA kernel, one GPU thread per
track, over batches of 1,000 to 1,000,000 tracks, on one NVIDIA L40S.

## Set-up

| Item | Value |
|---|---|
| Code | `Fast_extrapolator/cuda/fxg.cu` and `Fast_extrapolator/cuda/fxg/` |
| Models | every row of the CPU study except the Jacobian rows (list: `methods.list`) |
| Field | cubic map (project standard); trilinear read for time only |
| Precision | float; the LHCb adaptive steppers in double inside (as LHCb Rec) |
| Tracks | the 13,447 test tracks, 2,648.2 mm to 7,826 mm, repeated in their order to fill N |
| Time | CUDA events around one launch; median of 20 launches after 3 warm-up launches; block sizes 64, 128, 256 |
| Not timed | the copies to and from the GPU (reported apart in `transfers.csv`) |

## Checks

1. Port check (no GPU): `Fast_extrapolator/cuda/test/port_check.sh`. The
   host build of the same code against the original C++ program `fx` on made-up
   exports. In double: classical methods bit-identical, networks within 1e-9 µm.
   In float: rounding only (one float step at 1 m is 0.06 µm).
2. Gate (real data, GPU): `analysis/score_and_gate.py`. GPU end states against
   the original CPU program in float: 99 % of tracks within 0.5 µm, median and
   95 % of the error within 1 % (or 0.1 µm). The LHCb copies ran in double on the
   CPU: median and 95 % within 5 %.

## Steps

```
NVCC=<path>/nvcc ./build.sh                    # login node
# CPU reference end states: fx run ... precision=float, one per list line (login node)
condor_submit farm/gpu_job.sub                 # one L40S job; only on George's words
python analysis/score_and_gate.py ...
python analysis/make_plots.py ...
```

## Status

- 3 Dec 2026: code written and port-checked in the cloud.
- 3 Dec 2026: path network (network 4, 0 sweeps) ported (`fxg/path.h`). It
  compiles for sm_89 with 105 registers and no spills.
- 3 Dec 2026: real-data check on stbc-i2 (host build against `fx_av`, 13,447
  test tracks). Double: every classical method and the LHCb copies agree
  exactly; networks and polynomials agree within 1e-8 µm (summation order).
  Float: networks within 0.9 µm max, polynomials within 4.5 µm max.

### Finding: the LHCb adaptive steppers in float

`fx_av` runs the LHCb copies in double. In float, the step control picks
other steps for a few tracks. The median error then stops at a float floor:

| Method | Tolerance | Median, double (µm) | Median, float (µm) |
|---|---|---|---|
| LHCb Nyström | 10 µm | 4.617 | 4.616 |
| LHCb Nyström | 1 µm | 0.784 | 0.821 |
| LHCb Nyström | 0.3 µm | 0.187 | 0.288 |
| LHCb Nyström | 0.1 µm | 0.052 | 0.174 |
| Cash-Karp | 0.3 µm | 11.24 | 11.32 |

Repair (3 Dec): the GPU runs the LHCb copies in double inside, as `fx` and
LHCb Rec do; the states in and out stay float. `float=1` keeps the float
version. On the made-up check the double-inside version agrees with `fx` to
0.24 µm max (the float rounding of the end state). The L40S does double at
1/64 of the float rate, so these kernels are timed as LHCb would run them,
not as a float port would.
