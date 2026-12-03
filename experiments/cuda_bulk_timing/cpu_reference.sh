#!/bin/bash
# The CPU end states that the GPU is gated against: the original program of the
# CPU study (fx_av) on every scored line of methods.list, in float; the LHCb
# copies (rec_step, rec_cash_karp) in double, as the study ran them and as the
# GPU runs them inside. Login node, nice, one thread.
#   cpu_reference.sh FX_AV EXPORTS STATES OUTDIR
set -euo pipefail
fx=$1; exports=$2; states=$3; out=$4; here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
grep -v '^#' "$here/methods.list" | while read -r line; do
  declare -A k=(); for w in $line; do k[${w%%=*}]=${w#*=}; done
  [ "${k[timing_only]:-0}" = 1 ] && continue
  [ -n "${k[cpu_label]:-}" ] && continue
  m=${k[method]//:rolled=1/}
  p=float; case $m in rec_step*|rec_cash_karp*) p=double ;; esac
  nice -n 10 "$fx" run method="$m" precision=$p map=v8r1_up reader="${k[reader_cpu]:-${k[reader]:-cubic}}" \
    states="${k[states]:-$states}" z0="${k[z0]:-2648.2}" z1=7826.0 out="$out/${k[label]}.cpu.f64" \
    exports="${k[exports]:-$exports}" || echo "FAILED ${k[label]}"
  echo "done ${k[label]}"
done
