// The field readers on the device: copies of CubicPackage<R> and
// LinearPackage<R> of Fast_extrapolator/cpp/field/field_map.h, with the same
// arithmetic, reading a grid that the host has copied to the device.
//
// The grid is (Bx, By, Bz, 0) on every point, side by side, x fastest
// (point = ix + nx (iy + ny iz)), in tesla for the cubic coefficients and in
// the unit of the map file for the trilinear grid (times `scale`).
#pragma once

#include "common.h"

namespace fxg {

  template <class R>
  struct Quad {
    R v[4];
  };

  // ---------------------------------------------------------------- tricubic B-spline
  template <class R>
  struct CubicField {
    static constexpr double tesla_per_unit = 1.0;
    const Quad<R>* c = nullptr; // nx * ny * nz points
    int            nx = 0, ny = 0, nz = 0;
    R              inv[3]{}, low[3]{};

    FXG_HD void operator()( R x, R y, R z, R& bx, R& by, R& bz ) const {
      const R   position[3] = { x, y, z };
      const int n[3]        = { nx, ny, nz };
      R         w[3][4];
      int       index[3][4];
#pragma unroll
      for ( int a = 0; a < 3; ++a ) {
        const R   f  = ( position[a] - low[a] ) * inv[a];
        const R   fl = floor_( f );
        const int i  = static_cast<int>( fl );
        const R   t = f - fl, t2 = t * t, t3 = t2 * t, u = R( 1 ) - t;
        w[a][0] = u * u * u / R( 6 );
        w[a][1] = ( R( 3 ) * t3 - R( 6 ) * t2 + R( 4 ) ) / R( 6 );
        w[a][2] = ( R( -3 ) * t3 + R( 3 ) * t2 + R( 3 ) * t + R( 1 ) ) / R( 6 );
        w[a][3] = t3 / R( 6 );
#pragma unroll
        for ( int o = 0; o < 4; ++o ) {
          const int j = i + o - 1;
          index[a][o] = j < 0 ? 0 : ( j > n[a] - 1 ? n[a] - 1 : j );
        }
      }
      // The 4 x 4 rows of the stencil are not unrolled: unrolled, the compiler
      // issues all 64 loads at once and runs out of registers.
      R total[3] = { 0, 0, 0 };
#pragma unroll 1
      for ( int cz = 0; cz < 4; ++cz ) {
#pragma unroll 1
        for ( int b = 0; b < 4; ++b ) {
          const long base = static_cast<long>( nx ) * ( static_cast<long>( index[1][b] ) +
                                                        static_cast<long>( ny ) * index[2][cz] );
          R          row[3] = { 0, 0, 0 };
#pragma unroll
          for ( int a = 0; a < 4; ++a ) {
            const Quad<R> p = load_quad( c + base + index[0][a] );
#pragma unroll
            for ( int k = 0; k < 3; ++k ) row[k] += w[0][a] * p.v[k];
          }
          const R wzy = w[2][cz] * w[1][b];
#pragma unroll
          for ( int k = 0; k < 3; ++k ) total[k] += wzy * row[k];
        }
      }
      bx = total[0];
      by = total[1];
      bz = total[2];
    }

    // one 16-byte load (float) on the device
    static FXG_HD Quad<R> load_quad( const Quad<R>* p ) {
#if defined( __CUDA_ARCH__ )
      if constexpr ( sizeof( R ) == 4 ) {
        const float4 q = __ldg( reinterpret_cast<const float4*>( p ) );
        return Quad<R>{ { q.x, q.y, q.z, q.w } };
      } else {
        const double2 a = __ldg( reinterpret_cast<const double2*>( p ) );
        const double2 b = __ldg( reinterpret_cast<const double2*>( p ) + 1 );
        return Quad<R>{ { a.x, a.y, b.x, b.y } };
      }
#else
      return *p;
#endif
    }
  };

  // ---------------------------------------------------------------- trilinear, package arithmetic
  template <class R>
  struct LinearField {
    static constexpr double tesla_per_unit = 1.0;
    const Quad<R>* b = nullptr;
    int            nx = 0, ny = 0, nz = 0;
    R              inv[3]{}, low[3]{}, scale = 1;

    static FXG_HD int clamp_index( int i, int highest ) { return i < 0 ? 0 : ( i > highest ? highest : i ); }
    static FXG_HD R   clamp_unit( R t ) { return t < 0 ? R( 0 ) : ( t > 1 ? R( 1 ) : t ); }

    FXG_HD void operator()( R x, R y, R z, R& bx, R& by, R& bz ) const {
      const R    fx = ( x - low[0] ) * inv[0];
      const R    fy = ( y - low[1] ) * inv[1];
      const R    fz = ( z - low[2] ) * inv[2];
      // the original casts to long: truncation towards zero, then the clamp
      const int  ix = clamp_index( static_cast<int>( fx ), nx - 2 );
      const int  iy = clamp_index( static_cast<int>( fy ), ny - 2 );
      const int  iz = clamp_index( static_cast<int>( fz ), nz - 2 );
      const R    tx = clamp_unit( fx - static_cast<R>( ix ) );
      const R    ty = clamp_unit( fy - static_cast<R>( iy ) );
      const R    tz = clamp_unit( fz - static_cast<R>( iz ) );
      const long i000 = static_cast<long>( ix ) + static_cast<long>( nx ) * ( iy + static_cast<long>( ny ) * iz );
      const long dy = nx, dz = static_cast<long>( nx ) * ny;
      const Quad<R> c000 = CubicField<R>::load_quad( b + i000 );
      const Quad<R> c100 = CubicField<R>::load_quad( b + i000 + 1 );
      const Quad<R> c010 = CubicField<R>::load_quad( b + i000 + dy );
      const Quad<R> c110 = CubicField<R>::load_quad( b + i000 + dy + 1 );
      const Quad<R> c001 = CubicField<R>::load_quad( b + i000 + dz );
      const Quad<R> c101 = CubicField<R>::load_quad( b + i000 + dz + 1 );
      const Quad<R> c011 = CubicField<R>::load_quad( b + i000 + dz + dy );
      const Quad<R> c111 = CubicField<R>::load_quad( b + i000 + dz + dy + 1 );
      R             out[3];
#pragma unroll
      for ( int c = 0; c < 3; ++c ) {
        const R c00 = c000.v[c] * ( 1 - tx ) + c100.v[c] * tx;
        const R c10 = c010.v[c] * ( 1 - tx ) + c110.v[c] * tx;
        const R c01 = c001.v[c] * ( 1 - tx ) + c101.v[c] * tx;
        const R c11 = c011.v[c] * ( 1 - tx ) + c111.v[c] * tx;
        const R c0  = c00 * ( 1 - ty ) + c10 * ty;
        const R c1  = c01 * ( 1 - ty ) + c11 * ty;
        out[c]      = ( c0 * ( 1 - tz ) + c1 * tz ) * scale;
      }
      bx = out[0];
      by = out[1];
      bz = out[2];
    }
  };

} // namespace fxg
