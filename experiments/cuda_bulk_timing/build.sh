#!/bin/bash
# Build the GPU timing program fxg (Fast_extrapolator/cuda/fxg.cu) and its two
# host builds. Run from this folder:  NVCC=/path/to/nvcc ./build.sh
#
#   build/fxg              the GPU program: L40S (sm_89); the CUDA runtime is linked
#                          in; it runs in the EL9 image of the GPU farm
#   build/fxg_host         the same code for the CPU, float: the port check
#   build/fxg_host_double  the same code in double: the logic check against
#                          the original C++ in double
#   build/ptxas.log        registers and local memory of every kernel
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$here/../../Fast_extrapolator/cuda
NVCC=${NVCC:-nvcc}
# libstdc++ and libgcc are linked dynamically, from the system gcc 11 of EL9:
# the GPU jobs run in the EL9 (alma9) image, which has the same libraries.
# (A static libstdc++ from gcc 13 needs GLIBC_2.35; EL9 has 2.34.)
mkdir -p "$here/build"
"$NVCC" --version | tail -2
nice -n 10 "$NVCC" -std=c++17 -O3 -lineinfo \
  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 \
  -Xptxas -v -cudart static \
  "$src/fxg.cu" -o "$here/build/fxg" 2> "$here/build/ptxas.log" || { tail -40 "$here/build/ptxas.log"; exit 1; }
nice -n 10 g++ -std=c++17 -O3 -march=x86-64-v3 -fno-math-errno -x c++ "$src/fxg.cu" -o "$here/build/fxg_host"
nice -n 10 g++ -std=c++17 -O3 -march=x86-64-v3 -fno-math-errno -DFXG_DOUBLE -x c++ "$src/fxg.cu" -o "$here/build/fxg_host_double"
if objdump -T "$here/build/fxg" | grep -q GLIBC_2.3[5-9]; then echo "fxg needs glibc newer than EL9 (2.34)"; exit 1; fi
echo "built: $(ls "$here/build")"
