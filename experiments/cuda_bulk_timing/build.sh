#!/bin/bash
# Build the GPU timing program fxg (Fast_extrapolator/cuda/fxg.cu) and its two
# host builds. Run from this folder:  NVCC=/path/to/nvcc ./build.sh
#
#   build/fxg              the GPU program: L40S (sm_89); the CUDA runtime and
#                          libstdc++ are linked in, so the GPU nodes need only
#                          the driver
#   build/fxg_host         the same code for the CPU, float: the port check
#   build/fxg_host_double  the same code in double: the logic check against
#                          the original C++ in double
#   build/ptxas.log        registers and local memory of every kernel
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$here/../../Fast_extrapolator/cuda
NVCC=${NVCC:-nvcc}
# stbc-i2 has no 64-bit libstdc++.a; the CVMFS gcc 13.1 has one (STATIC_LIBSTDCXX
# overrides the folder)
STATIC_LIBSTDCXX=${STATIC_LIBSTDCXX:-/cvmfs/sft.cern.ch/lcg/releases/gcc/13.1.0-b3d18/x86_64-el9/lib64}
extra=(); [ -f "$STATIC_LIBSTDCXX/libstdc++.a" ] && extra=(-L"$STATIC_LIBSTDCXX")
mkdir -p "$here/build"
"$NVCC" --version | tail -2
nice -n 10 "$NVCC" -std=c++17 -O3 -lineinfo \
  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 \
  -Xptxas -v -cudart static -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc "${extra[@]}" \
  "$src/fxg.cu" -o "$here/build/fxg" 2> "$here/build/ptxas.log" || { tail -40 "$here/build/ptxas.log"; exit 1; }
nice -n 10 g++ -std=c++17 -O3 -march=x86-64-v3 -fno-math-errno -x c++ "$src/fxg.cu" -o "$here/build/fxg_host"
nice -n 10 g++ -std=c++17 -O3 -march=x86-64-v3 -fno-math-errno -DFXG_DOUBLE -x c++ "$src/fxg.cu" -o "$here/build/fxg_host_double"
echo "built: $(ls "$here/build")"
