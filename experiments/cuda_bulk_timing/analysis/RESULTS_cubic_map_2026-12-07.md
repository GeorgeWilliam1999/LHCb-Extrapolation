# GPU bulk timing: results on the CUBIC map (NVIDIA L40S, 7 Dec 2026)

One L40S (142 SMs, compute 8.9). One GPU thread per track. Float states; the
LHCb copies compute in double inside. Cubic field map. The time is the median
of 20 launches after 3 warm-up launches, for the fastest block size (64, 128
or 256) and the fastest network form. The copies to and from the GPU are not
included: 1.4 ns per track each way at N = 1e6.

Figures: `results/l40s_2026-12-07_cubic_map/1_accuracy_against_gpu_time.png`,
`2_time_against_batch_size.png`, `3_gpu_against_cpu.png`,
`4_cubic_against_trilinear.png`. Tables: `summary.csv`, `scores.csv`,
`timing.csv`, `kernels.csv`, `transfers.csv`.

## Gate (GPU end states against the CPU program)

45 of 48 scored lines pass. Three polynomial lines fail the track-by-track
part of the gate (99 % of tracks within 0.5 µm):

| Line | p99 difference (µm) | Max (µm) | Median, GPU (µm) | Median, CPU (µm) |
|---|---|---|---|---|
| Line + polynomial, degree 7 | 1.10 | 2.32 | 6.724 | 6.695 |
| Line + polynomial, degree 9 | 2.08 | 5.16 | 4.349 | 4.345 |
| 12 steps + polynomial, degree 9 | 0.67 | 3.22 | 2.923 | 2.921 |

The polynomial sums 462 to 1,287 terms. The GPU code sums them in another
order than the CPU code. In double the two agree to 1e-8 µm, so the port is
correct; in float the order changes the rounding. The medians agree within
0.5 %. The times of these three lines are valid.

## Time per track at N = 1e6

e = median endpoint error against RK6. Ratio = CPU time (one track per call,
one core, stbc-i3) / GPU time per track. The ratio compares costs; it is not a
like-for-like speed-up.

| Model | Setting | e (µm) | GPU (ns) | GPU at N = 1e5 (ns) | CPU (ns) | Ratio |
|---|---|---|---|---|---|---|
| Line + polynomial | degree 7 | 6.72 | 0.59 | 0.77 | 435 | 737 |
| HLT1 parametrised step | table | 63.7 | 0.81 | 0.60 | 404 | 497 |
| Network 2: line + one call | 2x64 | 4.42 | 0.90 | 1.13 | 263 | 291 |
| Line + polynomial | degree 9 | 4.35 | 1.49 | 1.79 | 780 | 522 |
| 4 steps + polynomial | degree 7 | 6.49 | 1.50 | 1.66 | 1,297 | 864 |
| Network 3: 4 steps + one call | 2x64 | 4.96 | 1.64 | 2.05 | 1,189 | 726 |
| Network 2: line + one call | 3x64 | 3.91 | 1.64 | 2.05 | 491 | 299 |
| 8 steps + polynomial | degree 7 | 3.67 | 2.45 | 2.41 | 2,119 | 864 |
| Network 3: 8 steps + one call | 2x64 | 2.60 | 2.56 | 2.81 | 2,001 | 781 |
| Fixed Nyström | 12 steps | 8.50 | 3.30 | 2.78 | 2,365 | 716 |
| Network 3: 12 steps + one call | 2x64 | 1.73 | 3.45 | 3.61 | 2,733 | 792 |
| Fixed RK4 | 8 steps | 13.2 | 4.23 | 3.38 | 2,895 | 685 |
| 12 steps + polynomial | degree 9 | 2.92 | 4.41 | 4.26 | 3,108 | 704 |
| Fixed Nyström | 19 steps | 1.69 | 5.30 | 4.37 | 3,654 | 689 |
| Fixed Nyström | 29 steps | 0.59 | 8.04 | 6.58 | 5,433 | 676 |
| Fixed RK4 | 19 steps | 1.75 | 10.7 | 8.26 | 6,643 | 619 |
| Network 2: line + one call | 2x128 | 3.23 | 13.9 | 13.1 | 919 | 66 |
| Fixed RK4 | 32 steps | 0.315 | 18.3 | 14.3 | 11,030 | 602 |
| Fixed RK4 | 64 steps | 0.077 | 36.8 | 28.7 | 21,850 | 594 |
| Cash-Karp (double inside) | 10 µm | 26.6 | 53.0 | 72.5 | 3,596 | 68 |
| LHCb adaptive Nyström (double inside) | 10 µm | 4.62 | 64.6 | 81.4 | 5,801 | 90 |
| LHCb adaptive Nyström (double inside) | 1 µm | 0.783 | 113 | 142 | 9,745 | 86 |
| LHCb adaptive Nyström (double inside) | 0.1 µm | 0.051 | 201 | 252 | 17,140 | 85 |
| Network 1: chained correction | 16 steps x 2 | 4.29 | 302 | 259 | 44,370 | 147 |
| Network 4: path network | alone | 523 | 784 | 260 | 25,700 | 33 |
| Network 1: chained correction | 64 steps x 2 | 0.73 | 1,242 | 1,050 | 160,300 | 129 |
| Network 1: chained correction | 256 steps x 2 | 0.25 | 4,975 | 4,220 | 699,900 | 141 |

The full list (43 models) is in `summary.csv`.

## Findings

1. Fixed-step methods and one-call networks cost 290 to 860 times less per
   track on the GPU than on one CPU core. The LHCb adaptive steppers in
   double cost 54 to 90 times less. The chained networks cost 130 to 150 times
   less. The path network and the 2x128 one-call network cost 33 and 66 times
   less: their hidden units live in local memory (1 to 2 kB per thread).
2. 12 Nyström steps + one call (2x64): e = 1.73 µm at 3.45 ns. 12 plain
   Nyström steps: e = 8.50 µm at 3.30 ns. The network gives 4.9x less median
   error for 4 % more time. 19 plain steps (1.69 µm) take 5.30 ns (1.5x; under
   2x, not a claim). The CPU study gave the same picture (15 % more time).
3. Line + one call (2x64): e = 4.42 µm at 0.90 ns. The HLT1 parametrised step:
   e = 63.7 µm at 0.81 ns. The network has 14x less median error for 11 % more
   time. The degree-9 polynomial reaches 4.35 µm at 1.49 ns.
4. The LHCb adaptive stepper in double is slow on the L40S (double runs at
   1/64 of the float rate). Fixed RK4 with 32 steps in float gives
   e = 0.315 µm at 18.3 ns; the LHCb stepper at 1 µm tolerance gives 0.78 µm
   at 113 ns.
5. The chained networks stay more than 10x slower than a classical method of
   the same median error. The 64x2 chain (0.73 µm, 1,242 ns) is 34x slower
   and 10x less accurate than 64 RK4 steps (0.077 µm, 36.8 ns).
6. The cubic field read is most of the cost of the classical methods. With the
   trilinear read, 12 Nyström steps take 0.33 ns instead of 3.30 ns (10x),
   19 RK4 steps 1.28 ns instead of 10.7 ns (8x), and the LHCb stepper at 5 µm
   27 ns instead of 77 ns (3x). Network 3 with 12 steps takes 1.13 ns instead of
   3.45 ns (3x). The chain and the path network change by 5 to 7 %: their
   cost is the network.

## Caveats

- The longest kernels are slower per track at N = 1e6 than at N = 1e5 (path
  network 784 against 260 ns; chains about 1.2x). The cause is not measured.
  A kernel of 0.8 to 5 s may run at a lower clock. `node_before.txt` has no
  clock data (no nvidia-smi in the image).
- One run, one GPU. The spread of the 20 launches is under 3 % at N = 1e6.
- The tracks are the 13,447 test tracks repeated to fill N.
- The networks use the exact tanh; the CPU study timed them with a fast tanh.
