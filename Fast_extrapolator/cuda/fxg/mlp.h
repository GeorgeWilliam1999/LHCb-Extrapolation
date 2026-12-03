// The forward pass of a tanh network, one track per thread.
//
// A network is `depth` hidden layers of `W` units, each followed by tanh, then
// a linear output layer (Body<R> of Fast_extrapolator/cpp/networks/networks.h).
// The sizes of the input and hidden layers are template arguments. The output
// layer is read one row at a time, when the caller needs that output
// (`output`), because some networks have hundreds of outputs that are used one
// stage after the other.
//
// Weights: layer l is W_l (out x in, row by row, as exported) and b_l. Every
// thread of a warp reads the same weight at the same time, so the read is one
// broadcast from the cache. Each sum starts from the bias and adds the
// products in the order of the inputs, as the original does for wide layers.
//
// Two forms of a layer:
//   unrolled  (up to 64 units, ROLLED false) both loops are unrolled, so that
//             the units stay in registers; the compiler then hoists many
//             weight loads and may run out of registers.
//   rolled    the loop over the outputs stays a loop; the units live in local
//             memory (the cache of the multiprocessor). Wider layers always
//             take this form.
// Both forms are timed; the faster one is reported.
#pragma once

#include "common.h"

namespace fxg {

  constexpr int MOST_LAYERS = 8;

  template <class R>
  struct Weights {
    int      layers = 0; // hidden layers + 1
    int      in[MOST_LAYERS]{}, out[MOST_LAYERS]{};
    const R* W[MOST_LAYERS]{}; // out x in, row by row
    const R* b[MOST_LAYERS]{};
  };

  template <class R, int IN, int W, int DEPTH, bool ROLLED = false>
  struct Hidden {
    static constexpr bool in_registers = !ROLLED && W <= 64;
    R                     h[W];

    // one dense layer with tanh: out[W] = tanh(w x + b), x[N]
    template <int N>
    static FXG_HD void layer( const R* w, const R* bb, const R* x, R* out ) {
      if constexpr ( in_registers ) {
        R acc[W];
#pragma unroll
        for ( int i = 0; i < W; ++i ) acc[i] = FXG_GLOBAL_LOAD( bb + i );
#pragma unroll
        for ( int j = 0; j < N; ++j ) {
          const R xj = x[j];
#pragma unroll
          for ( int i = 0; i < W; ++i ) acc[i] += FXG_GLOBAL_LOAD( w + i * N + j ) * xj;
        }
#pragma unroll
        for ( int i = 0; i < W; ++i ) out[i] = tanh_( acc[i] );
      } else {
#pragma unroll 1
        for ( int i = 0; i < W; ++i ) {
          R acc = FXG_GLOBAL_LOAD( bb + i );
#pragma unroll 8
          for ( int j = 0; j < N; ++j ) acc += FXG_GLOBAL_LOAD( w + i * N + j ) * x[j];
          out[i] = tanh_( acc );
        }
      }
    }

    // the hidden layers on the input x[IN]
    FXG_HD void forward( const Weights<R>& net, const R* x ) {
      layer<IN>( net.W[0], net.b[0], x, h );
#pragma unroll
      for ( int l = 1; l < DEPTH; ++l ) {
        R next[W];
        layer<W>( net.W[l], net.b[l], h, next );
#pragma unroll
        for ( int i = 0; i < W; ++i ) h[i] = next[i];
      }
    }

    // output k of the linear output layer
    FXG_HD R output( const Weights<R>& net, int k ) const {
      const R* w   = net.W[DEPTH] + k * W;
      R        acc = FXG_GLOBAL_LOAD( net.b[DEPTH] + k );
      if constexpr ( in_registers ) {
#pragma unroll
        for ( int j = 0; j < W; ++j ) acc += FXG_GLOBAL_LOAD( w + j ) * h[j];
      } else {
#pragma unroll 8
        for ( int j = 0; j < W; ++j ) acc += FXG_GLOBAL_LOAD( w + j ) * h[j];
      }
      return acc;
    }
  };

} // namespace fxg
