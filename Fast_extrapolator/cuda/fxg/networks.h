// The network methods on the device:
//   Chain       network 1: the stage network chained over the steps
//               (StageChain of Fast_extrapolator/cpp/networks/networks.h)
//   Corrected   networks 2 and 3, and their polynomial controls: a start
//               (straight line or K Nystrom steps) plus one correction
//               (CorrectedStart of Fast_extrapolator/cpp/corrections/corrected_start.h)
#pragma once

#include "classical.h"
#include "common.h"
#include "mlp.h"

namespace fxg {

  constexpr int MOST_STAGES = 16;

  // ---------------------------------------------------------------- network 1: the chain
  template <class R, class Field, int IN, int W, int DEPTH, bool ROLLED = false>
  struct Chain {
    Field      field;
    Weights<R> net;
    R          scale_of_inputs[5];
    R          scale_of_outputs[4];
    R          middle_of_start_planes, half_range_of_start_planes;
    R          first_plane, step_length;
    int        steps = 0, stages = 0, emitted = 0;
    bool       straight_line = false, per_track = false, summed = true;
    int        samples_of_the_scale = 16;
    int        sweeps_inside        = 0;
    R          nodes[MOST_STAGES], weights[MOST_STAGES], stage_matrix[MOST_STAGES * MOST_STAGES];

    FXG_HD void per_track_scale( const State<R>& s, R start_plane, R scale[4] ) const {
      const R dz = step_length;
      const R tx = s.tx, ty = s.ty;
      R       sum_B = 0, sum_y = 0;
      const R norm = sqrt_( R( 1 ) + tx * tx + ty * ty );
      for ( int m = 0; m < samples_of_the_scale; ++m ) {
        const R u  = ( static_cast<R>( m ) + R( 0.5 ) ) / static_cast<R>( samples_of_the_scale );
        const R sv = u * dz;
        R       Bx, By, Bz;
        field( s.x + tx * sv, s.y + ty * sv, start_plane + sv, Bx, By, Bz );
        Bx *= static_cast<R>( Field::tesla_per_unit );
        By *= static_cast<R>( Field::tesla_per_unit );
        Bz *= static_cast<R>( Field::tesla_per_unit );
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

    // state j (0 .. emitted - 1) that the network emits, from the raw outputs
    FXG_HD void emitted_state( const Hidden<R, IN, W, DEPTH, ROLLED>& hidden, const State<R>& s, const R scale[4], int j,
                               R out[4] ) const {
      R raw[4];
#pragma unroll
      for ( int c = 0; c < 4; ++c ) raw[c] = hidden.output( net, 4 * j + c );
      if ( straight_line ) {
        const R offset  = ( j < stages ? nodes[j] : R( 1 ) ) * step_length;
        const R line[4] = { s.x + s.tx * offset, s.y + s.ty * offset, s.tx, s.ty };
#pragma unroll
        for ( int c = 0; c < 4; ++c ) out[c] = line[c] + scale[c] * raw[c];
      } else {
#pragma unroll
        for ( int c = 0; c < 4; ++c ) out[c] = raw[c] * scale_of_outputs[c];
      }
    }

    FXG_HD State<R> operator()( State<R> s ) const {
      const int q = stages;
      const R   k = static_cast<R>( KAPPA * Field::tesla_per_unit ) * s.qop;
      R         Y[MOST_STAGES][4], F[MOST_STAGES][4];
      for ( int n = 0; n < steps; ++n ) {
        const R start_plane = first_plane + n * step_length;
        R       input[IN];
        input[0] = s.x / scale_of_inputs[0];
        input[1] = s.y / scale_of_inputs[1];
        input[2] = s.tx / scale_of_inputs[2];
        input[3] = s.ty / scale_of_inputs[3];
        input[4] = s.qop / scale_of_inputs[4];
        if constexpr ( IN > 5 ) input[5] = ( start_plane - middle_of_start_planes ) / half_range_of_start_planes;
        Hidden<R, IN, W, DEPTH, ROLLED> hidden;
        hidden.forward( net, input );
        R scale[4];
        if ( straight_line && per_track ) {
          per_track_scale( s, start_plane, scale );
        } else {
          for ( int c = 0; c < 4; ++c ) scale[c] = scale_of_outputs[c];
        }
        if ( !summed ) { // the end state is the last state that the network emits
          R end[4];
          emitted_state( hidden, s, scale, q, end );
          s.x = end[0], s.y = end[1], s.tx = end[2], s.ty = end[3];
          continue;
        }
        for ( int j = 0; j < q; ++j ) emitted_state( hidden, s, scale, j, Y[j] );
        const R S0[4] = { s.x, s.y, s.tx, s.ty };
        for ( int sweep = 0;; ++sweep ) {
          for ( int j = 0; j < q; ++j ) {
            F[j][0] = Y[j][2];
            F[j][1] = Y[j][3];
            slope_rates( field, Y[j][0], Y[j][1], Y[j][2], Y[j][3], k, start_plane + nodes[j] * step_length, F[j][2],
                         F[j][3] );
          }
          if ( sweep == sweeps_inside ) break;
          for ( int j = 0; j < q; ++j )
            for ( int c = 0; c < 4; ++c ) {
              R sum = 0;
              for ( int m = 0; m < q; ++m ) sum += stage_matrix[j * q + m] * F[m][c];
              Y[j][c] = S0[c] + step_length * sum;
            }
        }
        R end[4];
        for ( int c = 0; c < 4; ++c ) {
          R sum = 0;
          for ( int j = 0; j < q; ++j ) sum += weights[j] * F[j][c];
          end[c] = S0[c] + step_length * sum;
        }
        s.x = end[0], s.y = end[1], s.tx = end[2], s.ty = end[3];
      }
      return s;
    }
  };

  // ---------------------------------------------------------------- corrections
  constexpr int HIGHEST_DEGREE = 15;

  // The Legendre polynomial correction. The terms are summed in the order of
  // the nested loops a, b, c, d, e of the export (the CPU version sums them in
  // another order; the result differs in the last digits).
  template <class R>
  struct Polynomial {
    int      degree = 0;
    int      terms  = 0;
    R        inverse_scale[5];
    R        first[HIGHEST_DEGREE + 1], second[HIGHEST_DEGREE + 1];
    const R* coefficients = nullptr; // component c at c * terms

    FXG_HD void operator()( const State<R>& s, R out[4] ) const {
      const R u[5] = { s.x * inverse_scale[0], s.y * inverse_scale[1], s.tx * inverse_scale[2],
                       s.ty * inverse_scale[3], s.qop * inverse_scale[4] };
      R       L[5][HIGHEST_DEGREE + 1];
      for ( int j = 0; j < 5; ++j ) {
        L[j][0] = R( 1 );
        L[j][1] = u[j];
        for ( int k = 1; k < degree; ++k ) L[j][k + 1] = first[k] * u[j] * L[j][k] - second[k] * L[j][k - 1];
      }
      R   sum[4] = { 0, 0, 0, 0 };
      int t      = 0;
      for ( int a = 0; a <= degree; ++a )
        for ( int b = 0; b <= degree - a; ++b ) {
          const R pab = L[0][a] * L[1][b];
          for ( int c = 0; c <= degree - a - b; ++c ) {
            const R pabc = pab * L[2][c];
            for ( int d = 0; d <= degree - a - b - c; ++d ) {
              const R p = pabc * L[3][d];
              for ( int e = 0; e <= degree - a - b - c - d; ++e, ++t ) {
                const R pe = p * L[4][e];
#pragma unroll
                for ( int comp = 0; comp < 4; ++comp ) sum[comp] += FXG_GLOBAL_LOAD( coefficients + comp * terms + t ) * pe;
              }
            }
          }
        }
      for ( int comp = 0; comp < 4; ++comp ) out[comp] = u[4] * sum[comp];
    }
  };

  template <class R, int IN, int W, int DEPTH, bool ROLLED = false>
  struct NetworkCorrection {
    Weights<R> net;
    R          inverse_scale_of_inputs[5];
    R          scale_of_outputs[4];
    bool       times_qop            = false;
    R          inverse_scale_of_qop = 1;

    FXG_HD void operator()( const State<R>& s, R out[4] ) const {
      static_assert( IN == 5, "a correction network takes the five numbers of the start state" );
      const R input[5] = { s.x * inverse_scale_of_inputs[0], s.y * inverse_scale_of_inputs[1],
                           s.tx * inverse_scale_of_inputs[2], s.ty * inverse_scale_of_inputs[3],
                           s.qop * inverse_scale_of_inputs[4] };
      Hidden<R, IN, W, DEPTH, ROLLED> hidden;
      hidden.forward( net, input );
      const R factor = times_qop ? s.qop * inverse_scale_of_qop : R( 1 );
#pragma unroll
      for ( int c = 0; c < 4; ++c ) out[c] = hidden.output( net, c ) * scale_of_outputs[c] * factor;
    }
  };

  // start (straight line, or K Nystrom steps) + correction
  template <class R, class Field, class Correction>
  struct Corrected {
    Nystrom<R, Field> integrator; // used when steps > 0
    R                 z0 = 0, z1 = 0;
    int               steps = 0; // -1: no start; 0: the straight line
    Correction        correction;

    FXG_HD State<R> operator()( const State<R>& s ) const {
      State<R> end;
      if ( steps < 0 ) {
        end = { R( 0 ), R( 0 ), R( 0 ), R( 0 ), s.qop };
      } else if ( steps == 0 ) {
        const R length = z1 - z0;
        end            = { s.x + length * s.tx, s.y + length * s.ty, s.tx, s.ty, s.qop };
      } else {
        end = integrator( s );
      }
      R c[4];
      correction( s, c );
      end.x += c[0];
      end.y += c[1];
      end.tx += c[2];
      end.ty += c[3];
      return end;
    }
  };

} // namespace fxg
