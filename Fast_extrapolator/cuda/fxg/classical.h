// The classical methods on the device: copies of
//   RK4, Nystrom3          Fast_extrapolator/cpp/classical/{integrators,more_integrators}.h
//   RecSTEP                Fast_extrapolator/cpp/lhcb/rec_step.h       (LHCb adaptive Nystrom)
//   RecCashKarp            Fast_extrapolator/cpp/lhcb/rec_cash_karp.h  (LHCb Cash-Karp)
//   AllenUTT               Fast_extrapolator/cpp/lhcb/allen_utt.h      (HLT1 parametrised step)
// The LHCb copies run in double in the original; here the precision R is a
// template argument, so that they also run in float, as Allen does. No
// transport matrix is computed (the main lines of the CPU study have none).
#pragma once

#include <cstring>

#include "common.h"

namespace fxg {

  constexpr int MOST_PLANES = 129; // 128 fixed steps at most

  // ---------------------------------------------------------------- RK4 with equal steps
  template <class R, class Field>
  struct RK4 {
    Field field;
    R     z0, z1;
    int   steps;

    FXG_HD State<R> operator()( State<R> s ) const {
      const R h = ( z1 - z0 ) / steps;
      const R k = static_cast<R>( KAPPA * Field::tesla_per_unit ) * s.qop;
      for ( int n = 0; n < steps; ++n ) {
        const R z = z0 + n * h;
        R       a1x, a1y, a2x, a2y, a3x, a3y, a4x, a4y;
        slope_rates( field, s.x, s.y, s.tx, s.ty, k, z, a1x, a1y );
        const R half = R( 0.5 ) * h;
        const R tx2 = s.tx + half * a1x, ty2 = s.ty + half * a1y;
        slope_rates( field, s.x + half * s.tx, s.y + half * s.ty, tx2, ty2, k, z + half, a2x, a2y );
        const R tx3 = s.tx + half * a2x, ty3 = s.ty + half * a2y;
        slope_rates( field, s.x + half * tx2, s.y + half * ty2, tx3, ty3, k, z + half, a3x, a3y );
        const R tx4 = s.tx + h * a3x, ty4 = s.ty + h * a3y;
        slope_rates( field, s.x + h * tx3, s.y + h * ty3, tx4, ty4, k, z + h, a4x, a4y );
        const R sixth = h / R( 6.0 );
        const R nx    = s.x + sixth * ( s.tx + 2 * tx2 + 2 * tx3 + tx4 );
        const R ny    = s.y + sixth * ( s.ty + 2 * ty2 + 2 * ty3 + ty4 );
        const R ntx   = s.tx + sixth * ( a1x + 2 * a2x + 2 * a3x + a4x );
        const R nty   = s.ty + sixth * ( a1y + 2 * a2y + 2 * a3y + a4y );
        s.x = nx, s.y = ny, s.tx = ntx, s.ty = nty;
      }
      return s;
    }
  };

  // ---------------------------------------------------------------- Nystrom, three field points a step
  template <class R>
  FXG_HD void nystrom_slopes( R tx, R ty, R qop, const R B[3], R& dtx, R& dty ) {
    const R tx2  = tx * tx;
    const R ty2  = ty * ty;
    const R norm = sqrt_( R( 1 ) + tx2 + ty2 );
    dtx          = qop * ( norm * ( ty * ( tx * B[0] + B[2] ) - ( R( 1 ) + tx2 ) * B[1] ) );
    dty          = qop * ( norm * ( -tx * ( ty * B[1] + B[2] ) + ( R( 1 ) + ty2 ) * B[0] ) );
  }

  // `steps` equal steps on the planes planes[0 .. steps] (computed in double
  // on the host and rounded to R, as the original does).
  template <class R, class Field>
  struct Nystrom {
    Field field;
    int   steps = 0;
    R     planes[MOST_PLANES];

    FXG_HD State<R> operator()( State<R> s ) const {
      const R qop = static_cast<R>( KAPPA * Field::tesla_per_unit ) * s.qop;
      R       B0[3], B1[3], B2[3];
      field( s.x, s.y, planes[0], B0[0], B0[1], B0[2] );
      for ( int i = 0; i < steps; ++i ) {
        const R z = planes[i], dz = planes[i + 1] - planes[i];
        const R dz2 = dz * dz, half = R( 0.5 ) * dz;
        R       k0x, k0y, k1x, k1y, k2x, k2y, k3x, k3y;
        nystrom_slopes( s.tx, s.ty, qop, B0, k0x, k0y );
        field( s.x + half * s.tx + R( 0.125 ) * dz2 * k0x, s.y + half * s.ty + R( 0.125 ) * dz2 * k0y, z + half, B1[0],
               B1[1], B1[2] );
        nystrom_slopes( s.tx + half * k0x, s.ty + half * k0y, qop, B1, k1x, k1y );
        nystrom_slopes( s.tx + half * k1x, s.ty + half * k1y, qop, B1, k2x, k2y );
        field( s.x + dz * s.tx + R( 0.5 ) * dz2 * k2x, s.y + dz * s.ty + R( 0.5 ) * dz2 * k2y, z + dz, B2[0], B2[1],
               B2[2] );
        nystrom_slopes( s.tx + dz * k2x, s.ty + dz * k2y, qop, B2, k3x, k3y );
        const R fpos = dz2 * ( R( 1 ) / R( 6 ) ), fslo = dz * ( R( 1 ) / R( 6 ) );
        s.x          = s.x + dz * s.tx + ( k0x + k1x + k2x ) * fpos;
        s.y          = s.y + dz * s.ty + ( k0y + k1y + k2y ) * fpos;
        s.tx += ( k0x + k1x * R( 2 ) + k2x * R( 2 ) + k3x ) * fslo;
        s.ty += ( k0y + k1y * R( 2 ) + k2y * R( 2 ) + k3y ) * fslo;
        B0[0] = B2[0], B0[1] = B2[1], B0[2] = B2[2];
      }
      return s;
    }
  };

  // ---------------------------------------------------------------- the step factor of LHCb
  // FastRoots::invfifthroot of LHCbMath in double; x^(-1/5) of the library in float.
  FXG_HD double invfifthroot( double x ) {
    const double xa = fabs( x );
    std::int64_t i;
    memcpy( &i, &xa, sizeof( i ) );
    i = 0x4cb8bc2ffc470ddbLL - i / 5;
    double r;
    memcpy( &r, &i, sizeof( r ) );
    r += ( r - xa * ( ( r * r ) * ( r * r ) * ( r * r ) ) ) / 5;
    r += ( r - xa * ( ( r * r ) * ( r * r ) * ( r * r ) ) ) / 5;
    r += ( r - xa * ( ( r * r ) * ( r * r ) * ( r * r ) ) ) / 5;
    r += ( r - xa * ( ( r * r ) * ( r * r ) * ( r * r ) ) ) / 5;
    return copysign( r, x );
  }
  FXG_HD float invfifthroot( float x ) { return copysignf( powf( fabsf( x ), -0.2f ), x ); }

  // ---------------------------------------------------------------- LHCb adaptive Nystrom (Rec STEP)
  template <class R, class Field>
  struct RecSTEP {
    Field field;
    R     z_in, z_out;
    R     toleranceX = R( 0.005 ), minRKStep = R( 10 ), maxRKStep = R( 1000 ), initialRKStep = R( 1000 );
    R     sigma = R( 5.5 ), minStepScale = R( 0.125 ), maxStepScale = R( 4 ), safetyFactor = R( 1 );
    int   maxNumRKSteps = 1000;
    R     maxSlope = R( 10 ), maxCurvature = R( 1. / 1000. );

    struct Stage {
      R x, y, tx, ty, z;
      R dtx, dty;
      R B[3];
    };

    FXG_HD void derivatives( Stage& st, R qop ) const {
      const R tx2     = st.tx * st.tx;
      const R ty2     = st.ty * st.ty;
      const R qopnorm = qop * sqrt_( R( 1 ) + tx2 + ty2 );
      st.dtx          = qopnorm * ( st.ty * ( st.tx * st.B[0] + st.B[2] ) - ( R( 1 ) + tx2 ) * st.B[1] );
      st.dty          = qopnorm * ( -st.tx * ( st.ty * st.B[1] + st.B[2] ) + ( R( 1 ) + ty2 ) * st.B[0] );
    }
    FXG_HD void read( Stage& st ) const { field( st.x, st.y, st.z, st.B[0], st.B[1], st.B[2] ); }

    FXG_HD State<R> operator()( const State<R>& in ) const {
      const R qop = static_cast<R>( KAPPA * Field::tesla_per_unit ) * in.qop;
      Stage   pin{ in.x, in.y, in.tx, in.ty, z_in, 0, 0, { 0, 0, 0 } };
      const R zout      = z_out;
      const R totalStep = zout - pin.z;
      R       absstep   = min_( abs_( totalStep ), initialRKStep );
      const R direction = totalStep > 0 ? R( 1 ) : R( -1 );
      const R tol_inv   = R( 1 ) / toleranceX;
      Stage   st0, st1, st2, st3;
      int     laststep = -1, step = 0, numfailed = 0;
      bool    ok = true;
      while ( ok && abs_( pin.z - zout ) > R( 1e-6 ) ) {
        const Stage prev = pin;
        const R     dz   = absstep * direction;
        // evaluateRKStep
        if ( laststep != step ) {
          st0 = pin;
          if ( laststep > 0 ) {
            st0.B[0] = st3.B[0], st0.B[1] = st3.B[1], st0.B[2] = st3.B[2];
          } else {
            read( st0 );
          }
          derivatives( st0, qop );
          laststep = step;
        }
        const R dzdz = dz * dz, halfdz = R( 0.5 ) * dz;
        st1 = pin;
        st1.z += halfdz;
        st1.x += halfdz * pin.tx + R( 0.125 ) * dzdz * st0.dtx;
        st1.y += halfdz * pin.ty + R( 0.125 ) * dzdz * st0.dty;
        st1.tx += halfdz * st0.dtx;
        st1.ty += halfdz * st0.dty;
        read( st1 );
        derivatives( st1, qop );
        st2    = st1;
        st2.tx = pin.tx + halfdz * st1.dtx;
        st2.ty = pin.ty + halfdz * st1.dty;
        derivatives( st2, qop );
        st3 = pin;
        st3.z += dz;
        st3.x += dz * ( pin.tx + halfdz * st2.dtx );
        st3.y += dz * ( pin.ty + halfdz * st2.dty );
        st3.tx += dz * st2.dtx;
        st3.ty += dz * st2.dty;
        read( st3 );
        derivatives( st3, qop );
        pin.x += dz * pin.tx + dzdz / R( 6 ) * ( st0.dtx + st1.dtx + st2.dtx );
        pin.y += dz * pin.ty + dzdz / R( 6 ) * ( st0.dty + st1.dty + st2.dty );
        pin.tx += dz / R( 6 ) * ( st0.dtx + R( 2 ) * ( st1.dtx + st2.dtx ) + st3.dtx );
        pin.ty += dz / R( 6 ) * ( st0.dty + R( 2 ) * ( st1.dty + st2.dty ) + st3.dty );
        pin.z += dz;
        const R err0 = dzdz * ( st0.dtx - st1.dtx - st2.dtx + st3.dtx );
        const R err1 = dzdz * ( st0.dty - st1.dty - st2.dty + st3.dty );
        // the step control
        bool success = ( absstep <= minRKStep );
        if ( !success ) {
          const R e = max_( abs_( err0 ) * tol_inv, abs_( err1 ) * tol_inv );
          success   = ( e <= sigma );
          if ( !success ) ++numfailed;
          R factor = maxStepScale;
          if ( e > 1 ) {
            factor = max_( minStepScale, safetyFactor / sqrt_( sqrt_( e ) ) );
          } else if ( e > 0 ) {
            factor = min_( maxStepScale, safetyFactor * invfifthroot( e ) );
          }
          absstep *= factor;
          absstep = max_( minRKStep, min_( absstep, maxRKStep ) );
        }
        if ( success ) {
          ++step;
        } else {
          pin = prev;
        }
        const R z_diff = zout - pin.z;
        if ( absstep - ( direction * z_diff ) > 0 ) absstep = abs_( z_diff );
        if ( max_( abs_( pin.tx ), abs_( pin.ty ) ) > maxSlope ) {
          ok = false;
        } else if ( abs_( qop * st0.B[1] ) > maxCurvature ) {
          ok = false;
        } else if ( numfailed + step >= maxNumRKSteps ) {
          ok = false;
        }
      }
      if ( !ok ) return in;
      return { pin.x, pin.y, pin.tx, pin.ty, in.qop };
    }
  };

  // ---------------------------------------------------------------- LHCb Cash-Karp (Rec RungeKutta)
  template <class R, class Field>
  struct RecCashKarp {
    Field field;
    R     z_in, z_out;
    R     toleranceX = R( 0.001 ), relToleranceTx = R( 5e-5 ), minRKStep = R( 10 ), maxRKStep = R( 1000 );
    R     initialRKStep = R( 1000 ), sigma = R( 5.5 ), minStepScale = R( 0.125 ), maxStepScale = R( 4 );
    R     safetyFactor = R( 1 );
    int   most_iterations = 100000; // a guard the original does not have; never reached in the CPU study

    struct Stage {
      R s[4];
      R d[4];
    };

    FXG_HD void evaluate( Stage& st, R z, R qop ) const {
      R Bx, By, Bz;
      field( st.s[0], st.s[1], z, Bx, By, Bz );
      const R tx = st.s[2], ty = st.s[3];
      const R tx2 = tx * tx, ty2 = ty * ty;
      const R norm = sqrt_( R( 1 ) + tx2 + ty2 );
      const R Ax   = norm * ( ty * ( tx * Bx + Bz ) - ( R( 1 ) + tx2 ) * By );
      const R Ay   = norm * ( -tx * ( ty * By + Bz ) + ( R( 1 ) + ty2 ) * Bx );
      st.d[0] = tx, st.d[1] = ty, st.d[2] = qop * Ax, st.d[3] = qop * Ay;
    }

    FXG_HD State<R> operator()( const State<R>& in ) const {
      // the tableau CashKarp of the original, in R
      const R a[15] = { R( 1. / 5 ),         R( 3. / 40 ),     R( 9. / 40 ),       R( 3. / 10 ),
                        R( -9. / 10 ),       R( 6. / 5 ),      R( -11. / 54 ),     R( 5. / 2 ),
                        R( -70. / 27 ),      R( 35. / 27 ),    R( 1631. / 55296 ), R( 175. / 512 ),
                        R( 575. / 13824 ),   R( 44275. / 110592 ), R( 253. / 4096 ) };
      const R b[6]  = { R( 37. / 378 ), R( 0. ), R( 250. / 621 ), R( 125. / 594 ), R( 0. ), R( 512. / 1771 ) };
      const R bs[6] = { R( 2825. / 27648 ), R( 0. ), R( 18575. / 48384 ), R( 13525. / 55296 ), R( 277. / 14336 ),
                        R( 1. / 4 ) };
      R       state[4] = { in.x, in.y, in.tx, in.ty };
      const R qop      = static_cast<R>( KAPPA * Field::tesla_per_unit ) * in.qop;
      R       z        = z_in;
      const R zout     = z_out;
      const R totalStep   = zout - z;
      const R toleranceTx = toleranceX / abs_( totalStep );
      R       absstep     = min_( abs_( totalStep ), initialRKStep );
      const R direction   = totalStep > 0 ? R( 1 ) : R( -1 );
      Stage   stages[6];
      bool    reuse_first = false;
      int     iterations  = 0;
      while ( abs_( z - zout ) > R( 1e-6 ) && iterations++ < most_iterations ) {
        const R dz = absstep * direction;
        R       k[6][4];
        if ( !reuse_first ) {
          for ( int c = 0; c < 4; ++c ) stages[0].s[c] = state[c];
          evaluate( stages[0], z, qop );
        }
        for ( int c = 0; c < 4; ++c ) k[0][c] = dz * stages[0].d[c];
#pragma unroll
        for ( int m = 1; m != 6; ++m ) {
          R        st[4] = { state[0], state[1], state[2], state[3] };
          R        sz    = z;
          const R* row   = a + m * ( m - 1 ) / 2;
#pragma unroll
          for ( int j = 0; j < m; ++j ) {
            for ( int c = 0; c < 4; ++c ) st[c] += row[j] * k[j][c];
            sz += row[j] * dz;
          }
          for ( int c = 0; c < 4; ++c ) stages[m].s[c] = st[c];
          evaluate( stages[m], sz, qop );
          for ( int c = 0; c < 4; ++c ) k[m][c] = dz * stages[m].d[c];
        }
        R err[4] = { 0, 0, 0, 0 };
        R next[4] = { state[0], state[1], state[2], state[3] };
#pragma unroll
        for ( int m = 0; m != 6; ++m )
          for ( int c = 0; c < 4; ++c ) {
            err[c] += ( b[m] - bs[m] ) * k[m][c];
            next[c] += b[m] * k[m][c];
          }
        bool success = ( absstep <= minRKStep );
        if ( !success ) {
          const R normdx  = abs_( err[0] ) / toleranceX;
          const R normdy  = abs_( err[1] ) / toleranceX;
          const R deltatx = next[2] - state[2];
          const R normdtx = abs_( err[2] ) / ( toleranceTx + abs_( deltatx ) * relToleranceTx );
          const R e       = max_( normdx, max_( normdy, normdtx ) );
          success         = ( e <= sigma );
          R factor        = R( 1 );
          if ( e > 1 ) {
            factor = max_( minStepScale, safetyFactor / sqrt_( sqrt_( e ) ) );
          } else if ( e > 0 ) {
            factor = min_( maxStepScale, safetyFactor * invfifthroot( e ) );
          } else {
            factor = maxStepScale;
          }
          absstep = max_( minRKStep, min_( absstep * factor, maxRKStep ) );
        }
        if ( success ) {
          for ( int c = 0; c < 4; ++c ) state[c] = next[c];
          z += dz;
          reuse_first = false;
        } else {
          reuse_first = true;
        }
        if ( absstep > direction * ( zout - z ) ) absstep = abs_( zout - z );
      }
      return { state[0], state[1], state[2], state[3], in.qop };
    }
  };

  // ---------------------------------------------------------------- HLT1 parametrised step (Allen extrapUTT)
  struct UTTTables {
    // each table: nBinXMax * nBinYMax * degree floats, as in Allen
    const float *x00, *x10, *x01, *tx00, *tx10, *tx01;
    const float *y00, *y10, *y01, *ty00, *ty10, *ty01;
  };

  struct AllenUTT {
    static constexpr int nBinYMax = 50;
    static constexpr int DEGx1 = 7, DEGx2 = 9, DEGy1 = 5, DEGy2 = 7;
    UTTTables t;
    float     META[19];
    float     polarity = 1.f;

    static FXG_HD int off( int ix, int iy, int deg ) { return deg * ( nBinYMax * ix + iy ); }

    template <int DEG0, int DEG1>
    static FXG_HD void compute_state( const float* arr00, const float* arr10, const float* arr01, int ix, int iy,
                                      float gx, float gy, int sx, int sy, int rx, int ry, float ux, float uy, float fq,
                                      float& state_out, float& dq, float& dtx, float& dty ) {
      const float s0 = ( ( gy * gy - gy ) * 0.5f + ( !ry ) * sx * gx * gy );
      const float s1 = ( 1.f - ( gx * gx + gy * gy ) + sx * sy * gx * gy );
      const float s2 = ( ( gy * gy + gy ) * 0.5f - ry * sx * gx * gy );
      const float s3 = ( ( gx * gx - gx ) * 0.5f + ( !rx ) * sy * gx * gy );
      const float s4 = ( sx * sy * gx * gy );
      const float s5 = ( ( gx * gx + gx ) * 0.5f - rx * sy * gx * gy );
      const auto  coef_of = [&]( const float* arr, int DEG, int deg ) {
        return FXG_GLOBAL_LOAD( arr + off( ix, iy - 1, DEG ) + deg ) * s0 +
               FXG_GLOBAL_LOAD( arr + off( ix, iy, DEG ) + deg ) * s1 +
               FXG_GLOBAL_LOAD( arr + off( ix, iy + 1, DEG ) + deg ) * s2 +
               FXG_GLOBAL_LOAD( arr + off( ix - 1, iy, DEG ) + deg ) * s3 +
               FXG_GLOBAL_LOAD( arr + off( ix + sx, iy + sy, DEG ) + deg ) * s4 +
               FXG_GLOBAL_LOAD( arr + off( ix + 1, iy, DEG ) + deg ) * s5;
      };
      float ff = 1;
#pragma unroll
      for ( int deg = 0; deg < DEG0; deg++ ) {
        const float coef = coef_of( arr00, DEG0, deg );
        dq += ( deg + 1 ) * coef * ff;
        ff *= fq;
        state_out += coef * ff;
      }
      ff = 1;
#pragma unroll
      for ( int deg = 0; deg < DEG1; deg++ ) {
        const float coef = coef_of( arr10, DEG1, deg );
        const float term = coef * ux;
        dq += ( deg + 1 ) * term * ff;
        ff *= fq;
        state_out += term * ff;
        dtx += coef * ff;
      }
      ff = 1;
#pragma unroll
      for ( int deg = 0; deg < DEG1; deg++ ) {
        const float coef = coef_of( arr01, DEG1, deg );
        const float term = coef * uy;
        dq += ( deg + 1 ) * term * ff;
        ff *= fq;
        state_out += term * ff;
        dty += coef * ff;
      }
    }

    // extrapUTT; the derivatives are summed as in Allen (their cost is part of the step)
    template <class R>
    FXG_HD State<R> operator()( const State<R>& in ) const {
      float       x = static_cast<float>( in.x ), y = static_cast<float>( in.y );
      float       tx = static_cast<float>( in.tx ), ty = static_cast<float>( in.ty );
      const float qop = static_cast<float>( in.qop ) / 299.792458f * polarity;
      const float zi = META[0], zf = META[1];
      const float xx = x / ( zi * META[7] );
      const float yy = y / ( zi * META[8] );
      float       dx = META[11] * ( xx + 1.0f ) / 2.0f;
      int         ix = static_cast<int>( dx );
      dx -= ix;
      float dy = META[12] * ( yy + 1.0f ) / 2.0f;
      int   iy = static_cast<int>( dy );
      dy -= iy;
      const float DtxyInv = 1.0f / META[10];
      const float ziInv   = 1.0f / zi;
      const float bendx   = META[3] + META[4] * ( x * ziInv ) * ( x * ziInv ) + META[5] * ( y * ziInv ) * ( y * ziInv );
      const float bendy   = META[6] * ( x * ziInv ) * ( y * ziInv );
      const float ux      = ( tx - x * ziInv - bendx * qop ) * DtxyInv;
      const float uy      = ( ty - y * ziInv - bendy * qop ) * DtxyInv;
      float       gx = dx - 0.5f, gy = dy - 0.5f;
      if ( ix <= 0 ) {
        ix = 1;
        gx -= 1.f;
      }
      if ( ix >= META[11] - 1 ) {
        ix = static_cast<int>( META[11] ) - 2;
        gx += 1.f;
      }
      if ( iy <= 0 ) {
        iy = 1;
        gy -= 1.f;
      }
      if ( iy >= META[12] - 1 ) {
        iy = static_cast<int>( META[12] ) - 2;
        gy += 1.f;
      }
      const int rx = ( gx >= 0 ), sx = 2 * rx - 1, ry = ( gy >= 0 ), sy = 2 * ry - 1;
      x = x + tx * ( zf - zi );
      y = y + ty * ( zf - zi );
      float       dq[4] = { 0, 0, 0, 0 }, dtx[4] = { 0, 0, 0, 0 }, dty[4] = { 0, 0, 0, 0 };
      const float fq = qop * META[2];
      // the order of Allen: x, tx (with the x tables), y, ty
      compute_state<DEGx2, DEGx1>( t.x00, t.x10, t.x01, ix, iy, gx, gy, sx, sy, rx, ry, ux, uy, fq, x, dq[0], dtx[0],
                                   dty[0] );
      compute_state<DEGx2, DEGx1>( t.tx00, t.tx10, t.tx01, ix, iy, gx, gy, sx, sy, rx, ry, ux, uy, fq, tx, dq[2],
                                   dtx[2], dty[2] );
      compute_state<DEGy2, DEGy1>( t.y00, t.y10, t.y01, ix, iy, gx, gy, sx, sy, rx, ry, ux, uy, fq, y, dq[1], dtx[1],
                                   dty[1] );
      compute_state<DEGy2, DEGy1>( t.ty00, t.ty10, t.ty01, ix, iy, gx, gy, sx, sy, rx, ry, ux, uy, fq, ty, dq[3],
                                   dtx[3], dty[3] );
      // Allen uses the derivative sums for the transport matrix, and the CPU copy
      // keeps them; a test on their sum keeps the compiler from dropping them.
      const float keep = ( dq[0] + dq[1] + dq[2] + dq[3] ) + ( dtx[0] + dtx[1] + dtx[2] + dtx[3] ) +
                         ( dty[0] + dty[1] + dty[2] + dty[3] );
      const R     q    = ( keep == 1.0e38f ) ? R( 0 ) : in.qop;
      return { static_cast<R>( x ), static_cast<R>( y ), static_cast<R>( tx ), static_cast<R>( ty ), q };
    }
  };

} // namespace fxg
