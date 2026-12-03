// fxg: bulk timing of the extrapolation methods on a GPU.
//
//   fxg exports=DIR states=FILE z0=Z z1=Z list=FILE out=DIR
//       [mode=both|gpu|host] [batches=1000,10000,100000,1000000] [blocks=64,128,256]
//       [repeats=20] [warmup=3] [n=N] [device=0]
//
// FILE (states) holds the start states, rows of x, y, tx, ty, q/p as float64
// (the format of the CPU program fx). The list has one method a line, as
// blank-separated key=value pairs:
//
//   label=NAME method=METHOD [reader=cubic|linear] [map=NAME] [pre=rk4:N:ZEND]
//         [states=FILE] [exports=DIR] [z0=Z] [z1=Z]
// (a line's own start states, exports folder and planes; other keys such as
// model=, group=, setting= are for the analysis and are ignored here)
//
// METHOD uses the names of the CPU program:
//   rk4:N   nystrom:N   rec_step[:tolerance=T][:float=1]   rec_cash_karp[:tolerance=T][:float=1]
//   allen_utt[:polarity=P]   chain:RUN[:samples=K][:rolled=1]   corrected:NAME[:rolled=1]
//   path:KEY[:forward_only=1]   (the path network without sweeps, fxg/path.h)
// T is in mm, as in fx. rolled=1 asks for the rolled form of a network of up to
// 64 units (fxg/mlp.h); wider networks always take it. pre= carries the states first with N RK4 steps from
// z0 to ZEND (not timed): the HLT1 step starts at 2665 mm.
//
// For every method:
//   out/<label>.host.f64  the end states of the host build of the same code
//                         (mode host or both): the gate against the original C++
//   out/<label>.gpu.f64   the end states of the kernel (mode gpu or both)
//   out/timing.csv        one row per method, batch size and block size: the
//                         median, lowest and highest kernel time of `repeats`
//                         launches after `warmup` launches
//   out/kernels.csv       registers and local memory of each kernel
//   out/transfers.csv     the time to copy N states to the device and back
//
// The precision is float everywhere, except the LHCb adaptive steppers
// (rec_step, rec_cash_karp), which run in double inside as in fx and LHCb Rec;
// float=1 runs them in float. Without a CUDA compiler the file builds
// as plain C++ with mode=host only (g++ -x c++).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "fxg/load.h"

using namespace fxg;
#if defined( FXG_DOUBLE )
using R = double; // the host check of the logic: the port and the original in double agree to rounding
#else
using R = float;
#endif
using St = State<R>;

namespace {

  using Args = std::map<std::string, std::string>;

  Args parse( const std::vector<std::string>& words ) {
    Args args;
    for ( const auto& word : words ) {
      const auto equal = word.find( '=' );
      if ( equal == std::string::npos ) throw std::runtime_error( "not key=value: " + word );
      args[word.substr( 0, equal )] = word.substr( equal + 1 );
    }
    return args;
  }
  std::string need( const Args& a, const std::string& k ) {
    const auto f = a.find( k );
    if ( f == a.end() ) throw std::runtime_error( "missing " + k + "=" );
    return f->second;
  }
  std::string get( const Args& a, const std::string& k, const std::string& otherwise ) {
    const auto f = a.find( k );
    return f == a.end() ? otherwise : f->second;
  }
  std::vector<std::string> split( const std::string& text, char sep ) {
    std::vector<std::string> parts;
    std::stringstream        ss( text );
    std::string              p;
    while ( std::getline( ss, p, sep ) ) parts.push_back( p );
    return parts;
  }
  std::vector<long> numbers( const std::string& text ) {
    std::vector<long> v;
    for ( const auto& p : split( text, ',' ) ) v.push_back( std::stol( p ) );
    return v;
  }
  double option( const std::vector<std::string>& parts, const std::string& key, double otherwise ) {
    for ( const auto& p : parts )
      if ( p.rfind( key + "=", 0 ) == 0 ) return std::stod( p.substr( key.size() + 1 ) );
    return otherwise;
  }

#if defined( __CUDACC__ )
  template <class M>
  __global__ void carry_kernel( const M m, const St* __restrict__ in, St* __restrict__ out, int n ) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < n ) out[i] = m( in[i] );
  }
#endif

  // ---------------------------------------------------------------- one method, host and device
  struct Runner {
    virtual ~Runner() = default;
    virtual void host( const std::vector<St>& in, std::vector<St>& out ) const = 0;
#if defined( __CUDACC__ )
    virtual void launch( const St* in, St* out, int n, int block, cudaStream_t stream ) const = 0;
    virtual cudaFuncAttributes attributes() const                                            = 0;
#endif
  };

  template <class M>
  struct RunnerOf : Runner {
    M h, d;
    RunnerOf( const M& host_copy, const M& device_copy ) : h( host_copy ), d( device_copy ) {}
    void host( const std::vector<St>& in, std::vector<St>& out ) const override {
      out.resize( in.size() );
      for ( std::size_t i = 0; i < in.size(); ++i ) out[i] = h( in[i] );
    }
#if defined( __CUDACC__ )
    void launch( const St* in, St* out, int n, int block, cudaStream_t stream ) const override {
      carry_kernel<M><<<( n + block - 1 ) / block, block, 0, stream>>>( d, in, out, n );
    }
    cudaFuncAttributes attributes() const override {
      cudaFuncAttributes a{};
      FXG_CHECK( cudaFuncGetAttributes( &a, carry_kernel<M> ) );
      return a;
    }
#endif
  };

  template <class Make>
  std::unique_ptr<Runner> both( Arena& host_arena, Arena& device_arena, Make&& make ) {
    auto h = make( host_arena, true );
    auto d = make( device_arena, false );
    return std::make_unique<RunnerOf<decltype( h )>>( h, d );
  }

  // A method that works in double inside a float build: the LHCb adaptive
  // steppers. fx runs them in double, and LHCb Rec (HLT2) runs them in double;
  // in float their step control stops at a rounding floor (0.1 um tolerance:
  // median 0.17 um, against 0.05 um in double). The states come in and go out
  // in R; everything inside, the field read included, is double.
  template <class M>
  struct InDouble {
    M m;
    FXG_HD St operator()( const St& s ) const {
      const State<double> e = m( State<double>{ s.x, s.y, s.tx, s.ty, s.qop } );
      return St{ static_cast<R>( e.x ), static_cast<R>( e.y ), static_cast<R>( e.tx ), static_cast<R>( e.ty ),
                 static_cast<R>( e.qop ) };
    }
  };

  // ---------------------------------------------------------------- the world: maps and arenas
  struct World {
    std::string                      exports;
    HostArena                        host_arena;
#if defined( __CUDACC__ )
    DeviceArena                      device_arena;
#else
    HostArena                        device_arena; // unused without CUDA
#endif
    std::map<std::string, MapTables> maps;
    std::map<std::string, std::pair<CubicField<R>, CubicField<R>>>   cubic;  // host, device
    std::map<std::string, std::pair<LinearField<R>, LinearField<R>>> linear; // host, device
    std::map<std::string, std::pair<CubicField<double>, CubicField<double>>>   cubic_double;
    std::map<std::string, std::pair<LinearField<double>, LinearField<double>>> linear_double;

    const MapTables& map( const std::string& name ) {
      auto f = maps.find( name );
      if ( f == maps.end() ) f = maps.emplace( name, read_map_tables( exports + "/field_" + name ) ).first;
      return f->second;
    }
    // use(host field, device field)
    template <class Use>
    void with_field( const std::string& map_name, const std::string& reader, Use&& use ) {
      if ( reader == "cubic" ) {
        if ( !cubic.count( map_name ) )
          cubic[map_name] = { make_cubic<R>( map( map_name ), host_arena ), make_cubic<R>( map( map_name ), device_arena ) };
        use( cubic[map_name].first, cubic[map_name].second );
      } else if ( reader == "linear" ) {
        if ( !linear.count( map_name ) )
          linear[map_name] = { make_linear<R>( map( map_name ), host_arena ),
                               make_linear<R>( map( map_name ), device_arena ) };
        use( linear[map_name].first, linear[map_name].second );
      } else {
        throw std::runtime_error( "the readers are cubic and linear, not " + reader );
      }
    }
    // the same in double (the LHCb adaptive steppers)
    template <class Use>
    void with_double_field( const std::string& map_name, const std::string& reader, Use&& use ) {
      if ( reader == "cubic" ) {
        if ( !cubic_double.count( map_name ) )
          cubic_double[map_name] = { make_cubic<double>( map( map_name ), host_arena ),
                                     make_cubic<double>( map( map_name ), device_arena ) };
        use( cubic_double[map_name].first, cubic_double[map_name].second );
      } else if ( reader == "linear" ) {
        if ( !linear_double.count( map_name ) )
          linear_double[map_name] = { make_linear<double>( map( map_name ), host_arena ),
                                      make_linear<double>( map( map_name ), device_arena ) };
        use( linear_double[map_name].first, linear_double[map_name].second );
      } else {
        throw std::runtime_error( "the readers are cubic and linear, not " + reader );
      }
    }
  };

  // ---------------------------------------------------------------- the network shapes that are compiled
  // A chain takes 6 inputs (the state and the plane), a correction 5.
  template <class F>
  void with_chain_shape( const Shape& s, bool rolled, F&& f ) {
#define FXG_SHAPE( I, W, D )                                                                                           \
  if ( s.inputs == I && s.width == W && s.depth == D ) {                                                               \
    if ( rolled || W > 64 )                                                                                            \
      f( std::integral_constant<int, I>{}, std::integral_constant<int, W>{}, std::integral_constant<int, D>{},         \
         std::true_type{} );                                                                                           \
    else                                                                                                               \
      f( std::integral_constant<int, I>{}, std::integral_constant<int, W>{}, std::integral_constant<int, D>{},         \
         std::integral_constant<bool, ( W > 64 )>{} );                                                                 \
    return;                                                                                                            \
  }
    FXG_SHAPE( 6, 32, 2 )
    FXG_SHAPE( 6, 64, 2 )
    FXG_SHAPE( 6, 128, 2 )
    FXG_SHAPE( 6, 64, 3 )
    FXG_SHAPE( 6, 256, 2 )
    throw std::runtime_error( "no chain kernel is compiled for the shape " + s.text() );
  }
  template <class F>
  void with_correction_shape( const Shape& s, bool rolled, F&& f ) {
    FXG_SHAPE( 5, 32, 2 )
    FXG_SHAPE( 5, 64, 2 )
    FXG_SHAPE( 5, 64, 3 )
    FXG_SHAPE( 5, 128, 2 )
    FXG_SHAPE( 5, 256, 2 )
    throw std::runtime_error( "no correction kernel is compiled for the shape " + s.text() );
  }
  template <class F>
  void with_path_shape( const Shape& s, F&& f ) {
    constexpr bool rolled = true; // 256 units: always the rolled form
    FXG_SHAPE( 5, 256, 2 )
#undef FXG_SHAPE
    throw std::runtime_error( "no path kernel is compiled for the shape " + s.text() );
  }

  // ---------------------------------------------------------------- method name -> runner
  std::unique_ptr<Runner> make_runner( World& w, const std::string& method, const std::string& map_name,
                                       const std::string& reader, double z0, double z1, std::string& note ) {
    const auto              parts  = split( method, ':' );
    const std::string&      name   = parts.at( 0 );
    const bool              rolled = option( parts, "rolled", 0 ) != 0; // the rolled form of a network of <= 64 units
    std::unique_ptr<Runner> runner;
    if ( name == "allen_utt" ) {
      const fx::AllenUTT source   = fx::read_allen_utt( w.exports + "/allen_utt" );
      const float        polarity = static_cast<float>( option( parts, "polarity", 1 ) );
      note                        = "no field read; planes of the table";
      return both( w.host_arena, w.device_arena,
                   [&]( Arena& a, bool ) { return make_allen_utt( source, a, polarity ); } );
    }
    if ( ( name == "rec_step" || name == "rec_cash_karp" ) && option( parts, "float", 0 ) == 0 ) {
      note = "double inside (as fx and LHCb Rec)";
      w.with_double_field( map_name, reader, [&]( const auto& fh, const auto& fd ) {
        using Field     = std::decay_t<decltype( fh )>;
        const auto pick = [&]( bool is_host ) -> const Field& { return is_host ? fh : fd; };
        if ( name == "rec_step" ) {
          runner = both( w.host_arena, w.device_arena, [&]( Arena&, bool is_host ) {
            InDouble<RecSTEP<double, Field>> m;
            m.m.field      = pick( is_host );
            m.m.z_in       = z0;
            m.m.z_out      = z1;
            m.m.toleranceX = option( parts, "tolerance", 0.005 );
            return m;
          } );
        } else {
          runner = both( w.host_arena, w.device_arena, [&]( Arena&, bool is_host ) {
            InDouble<RecCashKarp<double, Field>> m;
            m.m.field          = pick( is_host );
            m.m.z_in           = z0;
            m.m.z_out          = z1;
            m.m.toleranceX     = option( parts, "tolerance", 0.001 );
            m.m.relToleranceTx = option( parts, "relative_tolerance_tx", 5e-5 );
            return m;
          } );
        }
      } );
      return runner;
    }
    w.with_field( map_name, reader, [&]( const auto& fh, const auto& fd ) {
      using Field     = std::decay_t<decltype( fh )>;
      const auto pick = [&]( bool is_host ) -> const Field& { return is_host ? fh : fd; };
      if ( name == "rk4" ) {
        const int steps = std::stoi( parts.at( 1 ) );
        runner          = both( w.host_arena, w.device_arena, [&]( Arena&, bool is_host ) {
          return RK4<R, Field>{ pick( is_host ), static_cast<R>( z0 ), static_cast<R>( z1 ), steps };
        } );
      } else if ( name == "nystrom" ) {
        const int steps = std::stoi( parts.at( 1 ) );
        if ( steps + 1 > MOST_PLANES ) throw std::runtime_error( "too many steps" );
        runner = both( w.host_arena, w.device_arena, [&]( Arena&, bool is_host ) {
          Nystrom<R, Field> m;
          m.field = pick( is_host );
          m.steps = steps;
          for ( int i = 0; i <= steps; ++i ) m.planes[i] = static_cast<R>( z0 + i * ( ( z1 - z0 ) / steps ) );
          return m;
        } );
      } else if ( name == "rec_step" ) {
        runner = both( w.host_arena, w.device_arena, [&]( Arena&, bool is_host ) {
          RecSTEP<R, Field> m;
          m.field      = pick( is_host );
          m.z_in       = static_cast<R>( z0 );
          m.z_out      = static_cast<R>( z1 );
          m.toleranceX = static_cast<R>( option( parts, "tolerance", 0.005 ) );
          return m;
        } );
      } else if ( name == "rec_cash_karp" ) {
        runner = both( w.host_arena, w.device_arena, [&]( Arena&, bool is_host ) {
          RecCashKarp<R, Field> m;
          m.field          = pick( is_host );
          m.z_in           = static_cast<R>( z0 );
          m.z_out          = static_cast<R>( z1 );
          m.toleranceX     = static_cast<R>( option( parts, "tolerance", 0.001 ) );
          m.relToleranceTx = static_cast<R>( option( parts, "relative_tolerance_tx", 5e-5 ) );
          return m;
        } );
      } else if ( name == "chain" ) {
        const std::string folder = w.exports + "/networks/" + parts.at( 1 );
        const fx::Meta    meta   = fx::read_meta( folder + "/meta" );
        const std::string kind   = meta.text( "kind" );
        if ( kind != "stage_network" && kind != "stage_network_with_a_physics_layer" )
          throw std::runtime_error( folder + " is not a stage network" );
        const Layers L       = read_layers( folder, meta );
        const int    samples = static_cast<int>( option( parts, "samples", 16 ) );
        note                 = "network " + L.shape.text();
        with_chain_shape( L.shape, rolled, [&]( auto I, auto W, auto D, auto Q ) {
          runner = both( w.host_arena, w.device_arena, [&]( Arena& a, bool is_host ) {
            Chain<R, Field, decltype( I )::value, decltype( W )::value, decltype( D )::value, decltype( Q )::value> m;
            m.field = pick( is_host );
            fill_chain( m, folder, meta, L, a, samples );
            return m;
          } );
        } );
      } else if ( name == "corrected" ) {
        const std::string folder     = w.exports + "/corrections/" + parts.at( 1 );
        const fx::Meta    meta       = fx::read_meta( folder + "/meta" );
        const std::string correction = meta.text( "correction" );
        if ( correction == "polynomial" ) {
          note   = "polynomial degree " + meta.text( "degree" );
          runner = both( w.host_arena, w.device_arena, [&]( Arena& a, bool is_host ) {
            Corrected<R, Field, Polynomial<R>> m;
            fill_start( m, meta, pick( is_host ), z0, z1 );
            m.correction = make_polynomial<R>( folder, meta, a );
            return m;
          } );
        } else if ( correction == "network" ) {
          const Layers L = read_layers( folder, meta );
          note           = "network " + L.shape.text();
          with_correction_shape( L.shape, rolled, [&]( auto I, auto W, auto D, auto Q ) {
            constexpr int  i = decltype( I )::value, wd = decltype( W )::value, d = decltype( D )::value;
            constexpr bool q = decltype( Q )::value;
            runner           = both( w.host_arena, w.device_arena, [&]( Arena& a, bool is_host ) {
              Corrected<R, Field, NetworkCorrection<R, i, wd, d, q>> m;
              fill_start( m, meta, pick( is_host ), z0, z1 );
              m.correction = make_network_correction<R, i, wd, d, q>( folder, meta, L, a );
              return m;
            } );
          } );
        } else {
          throw std::runtime_error( "unknown correction " + correction );
        }
      } else if ( name == "path" ) {
        const std::string folder = w.exports + "/path_networks/" + parts.at( 1 );
        const fx::Meta    meta   = fx::read_meta( folder + "/meta" );
        if ( meta.text( "kind" ) != "label_free_path_network" )
          throw std::runtime_error( folder + " is not a path network" );
        const Layers L            = read_layers( folder, meta );
        const bool   forward_only = option( parts, "forward_only", 0 ) != 0;
        note                      = "network " + L.shape.text() + ( forward_only ? ", forward only" : ", 0 sweeps" );
        with_path_shape( L.shape, [&]( auto I, auto W, auto D, auto Q ) {
          runner = both( w.host_arena, w.device_arena, [&]( Arena& a, bool is_host ) {
            PathNetwork<R, Field, decltype( I )::value, decltype( W )::value, decltype( D )::value, decltype( Q )::value> m;
            m.field = pick( is_host );
            fill_path( m, folder, meta, L, a );
            m.forward_only = forward_only;
            return m;
          } );
        } );
      } else {
        throw std::runtime_error( "no method is named " + name );
      }
    } );
    return runner;
  }

  // ---------------------------------------------------------------- files
  std::vector<St> read_states( const std::string& path, long n ) {
    const auto rows  = fx::read_f64( path );
    long       count = static_cast<long>( rows.size() / 5 );
    if ( n > 0 ) count = std::min( count, n );
    std::vector<St> s( static_cast<std::size_t>( count ) );
    for ( long i = 0; i < count; ++i )
      s[i] = { static_cast<R>( rows[5 * i] ), static_cast<R>( rows[5 * i + 1] ), static_cast<R>( rows[5 * i + 2] ),
               static_cast<R>( rows[5 * i + 3] ), static_cast<R>( rows[5 * i + 4] ) };
    return s;
  }
  void write_states( const std::string& path, const std::vector<St>& s ) {
    std::vector<double> rows( 5 * s.size() );
    for ( std::size_t i = 0; i < s.size(); ++i ) {
      rows[5 * i]     = s[i].x;
      rows[5 * i + 1] = s[i].y;
      rows[5 * i + 2] = s[i].tx;
      rows[5 * i + 3] = s[i].ty;
      rows[5 * i + 4] = s[i].qop;
    }
    fx::write_raw( path, rows );
  }

  double median_of( std::vector<double> v ) {
    std::sort( v.begin(), v.end() );
    const std::size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * ( v[m - 1] + v[m] );
  }

} // namespace

int main( int argc, char** argv ) {
  try {
    const Args        args = parse( std::vector<std::string>( argv + 1, argv + argc ) );
    World             world;
    world.exports          = need( args, "exports" );
    const std::string out  = need( args, "out" );
    const std::string mode = get( args, "mode", "both" );
#if !defined( __CUDACC__ )
    if ( mode != "host" ) throw std::runtime_error( "this build has no CUDA: use mode=host" );
#endif
    const bool        do_host = mode == "both" || mode == "host";
    const bool        do_gpu  = mode == "both" || mode == "gpu";
    const double      z0 = std::stod( need( args, "z0" ) ), z1 = std::stod( need( args, "z1" ) );
    const auto        states  = read_states( need( args, "states" ), std::stol( get( args, "n", "0" ) ) );
    const auto        batches = numbers( get( args, "batches", "1000,10000,100000,1000000" ) );
    const auto        blocks  = numbers( get( args, "blocks", "64,128,256" ) );
    const int         repeats = std::stoi( get( args, "repeats", "20" ) );
    const int         warmup  = std::stoi( get( args, "warmup", "3" ) );
    std::printf( "fxg: %zu start states, %s\n", states.size(), mode.c_str() );

    std::ifstream list( need( args, "list" ) );
    if ( !list ) throw std::runtime_error( "cannot open the list" );
    std::vector<Args> lines;
    for ( std::string line; std::getline( list, line ); ) {
      if ( line.empty() || line[0] == '#' ) continue;
      std::vector<std::string> words;
      std::istringstream       ss( line );
      for ( std::string word; ss >> word; ) words.push_back( word );
      lines.push_back( parse( words ) );
    }

#if defined( __CUDACC__ )
    std::ofstream timing, kernels, transfers;
    St *          d_in = nullptr, *d_out = nullptr;
    long          most = 0;
    cudaStream_t  stream{};
    cudaEvent_t   e0, e1;
    if ( do_gpu ) {
      FXG_CHECK( cudaSetDevice( std::stoi( get( args, "device", "0" ) ) ) );
      cudaDeviceProp prop{};
      FXG_CHECK( cudaGetDeviceProperties( &prop, std::stoi( get( args, "device", "0" ) ) ) );
      std::printf( "fxg: device %s, %d multiprocessors, compute %d.%d\n", prop.name, prop.multiProcessorCount,
                   prop.major, prop.minor );
      most = std::max( static_cast<long>( states.size() ), *std::max_element( batches.begin(), batches.end() ) );
      FXG_CHECK( cudaMalloc( &d_in, most * sizeof( St ) ) );
      FXG_CHECK( cudaMalloc( &d_out, most * sizeof( St ) ) );
      FXG_CHECK( cudaStreamCreate( &stream ) );
      FXG_CHECK( cudaEventCreate( &e0 ) );
      FXG_CHECK( cudaEventCreate( &e1 ) );
      timing.open( out + "/timing.csv" );
      timing << "label,method,reader,batch,block,median_ms,lowest_ms,highest_ms,ns_per_track,tracks_per_s,repeats,device\n";
      kernels.open( out + "/kernels.csv" );
      kernels << "label,method,reader,registers,local_bytes,constant_bytes,max_threads_per_block,note\n";
      // the copies of N states to the device and back (the same for every method)
      transfers.open( out + "/transfers.csv" );
      transfers << "batch,to_device_ms,to_host_ms\n";
      std::vector<St> big( static_cast<std::size_t>( most ) );
      for ( long i = 0; i < most; ++i ) big[i] = states[i % states.size()];
      for ( long N : batches ) {
        std::vector<double> to, back;
        for ( int r = 0; r < 5; ++r ) {
          float ms = 0;
          FXG_CHECK( cudaEventRecord( e0, stream ) );
          FXG_CHECK( cudaMemcpyAsync( d_in, big.data(), N * sizeof( St ), cudaMemcpyHostToDevice, stream ) );
          FXG_CHECK( cudaEventRecord( e1, stream ) );
          FXG_CHECK( cudaEventSynchronize( e1 ) );
          FXG_CHECK( cudaEventElapsedTime( &ms, e0, e1 ) );
          to.push_back( ms );
          FXG_CHECK( cudaEventRecord( e0, stream ) );
          FXG_CHECK( cudaMemcpyAsync( big.data(), d_in, N * sizeof( St ), cudaMemcpyDeviceToHost, stream ) );
          FXG_CHECK( cudaEventRecord( e1, stream ) );
          FXG_CHECK( cudaEventSynchronize( e1 ) );
          FXG_CHECK( cudaEventElapsedTime( &ms, e0, e1 ) );
          back.push_back( ms );
        }
        transfers << N << "," << median_of( to ) << "," << median_of( back ) << "\n";
      }
      // the timing input: the test states repeated in their order
      FXG_CHECK( cudaMemcpy( d_in, big.data(), most * sizeof( St ), cudaMemcpyHostToDevice ) );
    }
#endif

    for ( const Args& line : lines ) {
      const std::string label  = need( line, "label" );
      const std::string method = need( line, "method" );
      const std::string reader = get( line, "reader", "cubic" );
      const std::string map    = get( line, "map", get( args, "map", "cubic" ) );
      std::string       note;
      const auto        t0 = std::chrono::steady_clock::now();
      // a line may name its own exports folder and start states
      world.exports = get( line, "exports", need( args, "exports" ) );
      auto runner = make_runner( world, method, map, reader, std::stod( get( line, "z0", std::to_string( z0 ) ) ),
                                 std::stod( get( line, "z1", std::to_string( z1 ) ) ), note );
      // the start states, carried first when the method starts on another plane (not timed)
      std::vector<St> start = line.count( "states" ) ? read_states( line.at( "states" ), std::stol( get( args, "n", "0" ) ) )
                                                      : states;
      if ( line.count( "pre" ) ) {
        const auto  p      = split( line.at( "pre" ), ':' );
        std::string unused;
        auto        carry  = make_runner( world, "rk4:" + p.at( 1 ), map, reader, z0, std::stod( p.at( 2 ) ), unused );
        std::vector<St> carried;
        carry->host( start, carried );
        start = carried;
      }
      if ( do_host ) {
        std::vector<St> end;
        runner->host( start, end );
        write_states( out + "/" + label + ".host.f64", end );
      }
#if defined( __CUDACC__ )
      if ( do_gpu ) {
        const int n = static_cast<int>( start.size() );
        // the scored run: the test states once, in their order
        St* d_start = nullptr;
        FXG_CHECK( cudaMalloc( &d_start, n * sizeof( St ) ) );
        FXG_CHECK( cudaMemcpy( d_start, start.data(), n * sizeof( St ), cudaMemcpyHostToDevice ) );
        runner->launch( d_start, d_out, n, 128, stream );
        FXG_CHECK( cudaGetLastError() );
        FXG_CHECK( cudaStreamSynchronize( stream ) );
        std::vector<St> end( n );
        FXG_CHECK( cudaMemcpy( end.data(), d_out, n * sizeof( St ), cudaMemcpyDeviceToHost ) );
        write_states( out + "/" + label + ".gpu.f64", end );
        // the timed runs: the start states repeated to N
        std::vector<St> big( static_cast<std::size_t>( most ) );
        for ( long i = 0; i < most; ++i ) big[i] = start[i % start.size()];
        FXG_CHECK( cudaMemcpy( d_in, big.data(), most * sizeof( St ), cudaMemcpyHostToDevice ) );
        FXG_CHECK( cudaFree( d_start ) );
        const cudaFuncAttributes a = runner->attributes();
        kernels << label << "," << method << "," << reader << "," << a.numRegs << "," << a.localSizeBytes << ","
                << a.constSizeBytes << "," << a.maxThreadsPerBlock << ",\"" << note << "\"\n";
        for ( long N : batches ) {
          for ( long block : blocks ) {
            if ( block > a.maxThreadsPerBlock ) continue;
            for ( int r = 0; r < warmup; ++r ) runner->launch( d_in, d_out, static_cast<int>( N ), static_cast<int>( block ), stream );
            FXG_CHECK( cudaGetLastError() );
            std::vector<double> ms;
            for ( int r = 0; r < repeats; ++r ) {
              FXG_CHECK( cudaEventRecord( e0, stream ) );
              runner->launch( d_in, d_out, static_cast<int>( N ), static_cast<int>( block ), stream );
              FXG_CHECK( cudaEventRecord( e1, stream ) );
              FXG_CHECK( cudaEventSynchronize( e1 ) );
              float t = 0;
              FXG_CHECK( cudaEventElapsedTime( &t, e0, e1 ) );
              ms.push_back( t );
            }
            FXG_CHECK( cudaGetLastError() );
            const double med = median_of( ms );
            timing << label << "," << method << "," << reader << "," << N << "," << block << "," << med << ","
                   << *std::min_element( ms.begin(), ms.end() ) << "," << *std::max_element( ms.begin(), ms.end() )
                   << "," << med * 1e6 / N << "," << N / ( med * 1e-3 ) << "," << repeats << ","
                   << get( args, "device", "0" ) << "\n";
          }
        }
        timing.flush();
        kernels.flush();
      }
#endif
      const double seconds = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
      std::printf( "fxg: %-40s %-40s %6.1f s  %s\n", label.c_str(), method.c_str(), seconds, note.c_str() );
      std::fflush( stdout );
    }
#if defined( __CUDACC__ )
    if ( do_gpu ) {
      cudaFree( d_in );
      cudaFree( d_out );
    }
#endif
    return 0;
  } catch ( const std::exception& e ) {
    std::fprintf( stderr, "fxg: %s\n", e.what() );
    return 1;
  }
}
