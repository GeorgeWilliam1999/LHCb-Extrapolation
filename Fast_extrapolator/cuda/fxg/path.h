// The label-free path network (family 4) on the device: PathNetwork of
// experiments/accuracy_vs_speed/cpp/path_network.h with sweeps=0 (the row
// "A1 alone"). No Newton sweep is ported.
//
// One call: the body (5 -> W -> ... -> 4 N q) on the start state over the
// scale of the inputs; the per-track scale with the whole region as one step
// (16 field samples on the straight line over the length L); every stage state
// = straight line at its plane + scale * raw output; the rates at every stage
// (slope_rates); the plane states summed with the weights b; the end state is
// the last plane state. q/p is carried unchanged.
//
// The 4 N q outputs are read one stage at a time (Hidden::output), not kept in
// an array, and the plane state is summed as the stages come, in the order of
// the original (a step: sum = 0, sum += b_i F_i over i, P += h sum).
//
// forward_only=1: the body alone, all 4 N q outputs, as the CPU program does.
// It returns the raw outputs of the last stage as (x, y, tx, ty) and q/p
// unchanged; the other outputs are added times zero so that the compiler keeps
// them (the result is the same unless an output is not finite).
//
// The stage planes live in the struct when there are at most MOST_PATH_PLANES
// of them, otherwise in the arena (`far_planes`).
#pragma once

#include "common.h"
#include "mlp.h"

namespace fxg {

  constexpr int MOST_PATH_STAGES = 4; // as read_path_network
  constexpr int MOST_PATH_PLANES = 129;

  template <class R, class Field, int IN, int W, int DEPTH, bool ROLLED = true>
  struct PathNetwork {
    Field      field;
    Weights<R> net;
    R          scale_of_inputs[5];
    R          first_plane = 0, step_length = 0, length = 0;
    int        steps = 0, stages = 0, samples_of_the_scale = 16;
    bool       forward_only = false;
    R          weights[MOST_PATH_STAGES];
    R          planes[MOST_PATH_PLANES]; // the N q stage planes, when they fit
    const R*   far_planes = nullptr;     // otherwise here

    FXG_HD R stage_plane( int j ) const { return far_planes ? FXG_GLOBAL_LOAD( far_planes + j ) : planes[j]; }

    // PathNetwork::per_track_scale: StageChain's with the whole region as the step
    FXG_HD void per_track_scale( const State<R>& s, R scale[4] ) const {
      const R dz = length, tx = s.tx, ty = s.ty;
      R       sum_B = 0, sum_y = 0;
      const R norm = sqrt_( R( 1 ) + tx * tx + ty * ty );
      for ( int m = 0; m < samples_of_the_scale; ++m ) {
        const R u  = ( static_cast<R>( m ) + R( 0.5 ) ) / static_cast<R>( samples_of_the_scale );
        const R sv = u * dz;
        R       Bx, By, Bz;
        field( s.x + tx * sv, s.y + ty * sv, first_plane + sv, Bx, By, Bz );
        sum_B += sqrt_( Bx * Bx + By * By + Bz * Bz );
        sum_y += norm * ( ( R( 1 ) + ty * ty ) * abs_( Bx ) + abs_( tx * ty * By ) + abs_( tx * Bz ) );
      }
      const R I_B    = sum_B / static_cast<R>( samples_of_the_scale ) * abs_( dz );
      const R I_y    = sum_y / static_cast<R>( samples_of_the_scale ) * abs_( dz );
      const R qop    = abs_( s.qop );
      const R base_x = static_cast<R>( KAPPA ) * qop * I_B;
      const R base_y = max_( static_cast<R>( KAPPA ) * qop * I_y, R( 1e-3 ) * base_x );
      const R half   = abs_( dz ) / R( 2 );
      scale[0]       = max_( base_x * half, R( 1e-9 ) );
      scale[1]       = max_( base_y * half, R( 1e-9 ) );
      scale[2]       = max_( base_x, R( 1e-12 ) );
      scale[3]       = max_( base_y, R( 1e-12 ) );
    }

    FXG_HD State<R> operator()( State<R> s ) const {
      const int N = steps, q = stages, M = N * q;
      R         input[IN];
      input[0] = s.x / scale_of_inputs[0];
      input[1] = s.y / scale_of_inputs[1];
      input[2] = s.tx / scale_of_inputs[2];
      input[3] = s.ty / scale_of_inputs[3];
      input[4] = s.qop / scale_of_inputs[4];
      Hidden<R, IN, W, DEPTH, ROLLED> hidden;
      hidden.forward( net, input );
      if ( forward_only ) {
        R rest = 0;
        for ( int o = 0; o < 4 * ( M - 1 ); ++o ) rest += hidden.output( net, o );
        rest *= R( 0 );
        s.x  = hidden.output( net, 4 * ( M - 1 ) ) + rest;
        s.y  = hidden.output( net, 4 * ( M - 1 ) + 1 ) + rest;
        s.tx = hidden.output( net, 4 * ( M - 1 ) + 2 ) + rest;
        s.ty = hidden.output( net, 4 * ( M - 1 ) + 3 ) + rest;
        return s;
      }
      R scale[4];
      per_track_scale( s, scale );
      const R k    = static_cast<R>( KAPPA * Field::tesla_per_unit ) * s.qop;
      R       P[4] = { s.x, s.y, s.tx, s.ty };
      for ( int n = 0; n < N; ++n ) {
        R sum[4] = { 0, 0, 0, 0 };
        for ( int i = 0; i < q; ++i ) {
          const int j       = n * q + i;
          const R   plane   = stage_plane( j );
          const R   offset  = plane - first_plane;
          const R   line[4] = { s.x + s.tx * offset, s.y + s.ty * offset, s.tx, s.ty };
          R         S[4];
#pragma unroll
          for ( int c = 0; c < 4; ++c ) S[c] = line[c] + scale[c] * hidden.output( net, 4 * j + c );
          R F[4];
          F[0] = S[2], F[1] = S[3];
          slope_rates( field, S[0], S[1], S[2], S[3], k, plane, F[2], F[3] );
#pragma unroll
          for ( int c = 0; c < 4; ++c ) sum[c] += weights[i] * F[c];
        }
#pragma unroll
        for ( int c = 0; c < 4; ++c ) P[c] = P[c] + step_length * sum[c];
      }
      s.x = P[0], s.y = P[1], s.tx = P[2], s.ty = P[3];
      return s;
    }
  };

} // namespace fxg
