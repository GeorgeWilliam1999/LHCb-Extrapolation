#!/bin/bash
# The port check on synthetic exports (a smooth made-up field, random weights,
# random tables): every method of fxg (host build) against the original CPU
# program fx, in double (the logic: agreement to 1e-9 um) and in float
# (rounding only). Needs g++ and numpy; no GPU.
#   port_check.sh WORKDIR
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); w=$1; mkdir -p "$w"
cpp=$here/../../cpp; cu=$here/..
python3 "$here/make_synthetic_exports.py" "$w/exports"
g++ -std=c++20 -O3 -march=native -fno-math-errno "$cpp/bench/fx.cpp" -o "$w/fx" -lmvec -lm
g++ -std=c++17 -O3 -march=native -fno-math-errno -x c++ "$cu/fxg.cu" -o "$w/fxg_host"
g++ -std=c++17 -O3 -march=native -fno-math-errno -DFXG_DOUBLE -x c++ "$cu/fxg.cu" -o "$w/fxg_host_double"
for p in float double; do
  o=$w/$p; mkdir -p "$o"; bin=$w/fxg_host; [ $p = double ] && bin=$w/fxg_host_double
  "$bin" exports="$w/exports" states="$w/exports/states.f64" z0=2648.2 z1=7826.0 list="$here/synthetic.list" out="$o" mode=host > /dev/null
  while read -r l; do
    lab=$(echo "$l" | sed 's/.*label=\([^ ]*\).*/\1/'); m=$(echo "$l" | sed 's/.*method=\([^ ]*\).*/\1/')
    r=$(echo "$l" | grep -o 'reader=[a-z]*' | cut -d= -f2 || true); r=${r:-cubic}; m=${m//:rolled=1/}
    "$w/fx" run method="$m" precision=$p map=cubic reader="$r" states="$w/exports/states.f64" z0=2648.2 z1=7826.0 \
      out="$o/$lab.cpu.f64" exports="$w/exports"
  done < "$here/synthetic.list"
  echo "== $p (the LHCb copies run in double inside in both programs; in float only the input and output are rounded)"
  python3 "$here/compare_end_states.py" "$o"
done
