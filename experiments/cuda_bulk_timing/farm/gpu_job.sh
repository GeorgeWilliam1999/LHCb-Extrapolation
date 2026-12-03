#!/bin/bash
# One GPU job: the scored run and the timing of every method of a list.
#   gpu_job.sh LIST OUTDIR
# Environment: FXG_EXPORTS (exports folder), FXG_STATES (start states),
# FXG_BIN (the fxg binary). The node and its GPU clocks are written first.
set -uo pipefail
list=$1; out=$2
mkdir -p "$out"
{ hostname; date -Is; nvidia-smi; nvidia-smi -q -d CLOCK,PERFORMANCE; } > "$out/node_before.txt" 2>&1
"$FXG_BIN" exports="$FXG_EXPORTS" states="$FXG_STATES" z0=2648.2 z1=7826.0 map=v8r1_up \
  list="$list" out="$out" mode=gpu batches=1000,10000,100000,1000000 blocks=64,128,256 repeats=20 warmup=3 \
  > "$out/fxg.log" 2>&1
status=$?
{ date -Is; nvidia-smi -q -d CLOCK,PERFORMANCE,TEMPERATURE; } > "$out/node_after.txt" 2>&1
exit $status
