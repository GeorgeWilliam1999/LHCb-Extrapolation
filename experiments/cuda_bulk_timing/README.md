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
| Precision | float everywhere |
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

- 3 Dec 2026: code written and port-checked in the cloud; the path network
  (network 4) waits for its source on stbc (`experiments/accuracy_vs_speed/cpp/path_network.h`).
