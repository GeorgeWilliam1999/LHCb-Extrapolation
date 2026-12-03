// fxg: the extrapolation methods of the experiment, written once for the CPU
// and the GPU.
//
// Every function here is a plain function of plain data. Compiled by a CUDA
// compiler, it runs on the device and on the host; compiled by a C++ compiler,
// it runs on the host. The host build checks the port against the original
// C++ (Fast_extrapolator/cpp) track by track; the device build is timed.
//
// The arithmetic follows the original term by term. Two kinds of difference
// remain, both at the level of rounding: a network layer sums its products in
// another order, and the device math library rounds some functions (tanh,
// sqrt) differently in the last bit.
#pragma once

#include <cmath>
#include <cstdint>

#if defined( __CUDACC__ )
#  define FXG_HD __host__ __device__ __forceinline__
#  define FXG_GLOBAL_LOAD( p ) fxg::load_global( p )
#else
#  define FXG_HD inline
#  define FXG_GLOBAL_LOAD( p ) ( *( p ) )
#endif

namespace fxg {

  constexpr double KAPPA = 1.0e-3;

  template <class R>
  struct State {
    R x, y, tx, ty, qop;
  };

  // A read of memory that every thread of a warp reads at once (weights, map):
  // through the read-only cache on the device.
  template <class T>
  FXG_HD T load_global( const T* p ) {
#if defined( __CUDA_ARCH__ )
    return __ldg( p );
#else
    return *p;
#endif
  }

  // The math of one precision, by name, so that the float version never
  // calls a double function on the device.
  FXG_HD float  sqrt_( float a ) { return sqrtf( a ); }
  FXG_HD double sqrt_( double a ) { return sqrt( a ); }
  FXG_HD float  abs_( float a ) { return fabsf( a ); }
  FXG_HD double abs_( double a ) { return fabs( a ); }
  FXG_HD float  tanh_( float a ) { return tanhf( a ); }
  FXG_HD double tanh_( double a ) { return tanh( a ); }
  FXG_HD float  floor_( float a ) { return floorf( a ); }
  FXG_HD double floor_( double a ) { return floor( a ); }
  FXG_HD float  pow_( float a, float b ) { return powf( a, b ); }
  FXG_HD double pow_( double a, double b ) { return pow( a, b ); }
  template <class R>
  FXG_HD R max_( R a, R b ) {
    return a > b ? a : b;
  }
  template <class R>
  FXG_HD R min_( R a, R b ) {
    return a < b ? a : b;
  }

  // The rates of the two slopes at one point with the field B (in the unit of
  // the reader); k = kappa * tesla_per_unit * q/p. integrators.h slope_rates.
  template <class R>
  FXG_HD void slope_rates_of( R tx, R ty, R k, R bx, R by, R bz, R& dtx, R& dty ) {
    const R N = sqrt_( R( 1 ) + tx * tx + ty * ty );
    dtx       = k * N * ( tx * ty * bx - ( R( 1 ) + tx * tx ) * by + ty * bz );
    dty       = k * N * ( ( R( 1 ) + ty * ty ) * bx - tx * ty * by - tx * bz );
  }

  template <class R, class Field>
  FXG_HD void slope_rates( const Field& field, R x, R y, R tx, R ty, R k, R z, R& dtx, R& dty ) {
    R bx, by, bz;
    field( x, y, z, bx, by, bz );
    slope_rates_of( tx, ty, k, bx, by, bz, dtx, dty );
  }

} // namespace fxg
