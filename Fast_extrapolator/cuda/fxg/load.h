// Building the methods from the exports of the experiment
// (<exports>/field_<map>, networks/<run>, corrections/<name>, allen_utt), in
// the same files and the same method names as the CPU program
// Fast_extrapolator/cpp/bench/fx.cpp.
//
// Every table is placed twice: in host memory, for the host build of the
// method (the gate against the original C++), and in device memory, for the
// timed kernel. An Arena hands out the pointer of one or the other; the same
// builder code fills both copies of a method.
#pragma once

#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../cpp/common/io.h"
#include "../../cpp/lhcb/allen_utt.h"
#include "classical.h"
#include "field.h"
#include "networks.h"
#include "path.h"

#if defined( __CUDACC__ )
#  include <cuda_runtime.h>
#  define FXG_CHECK( call )                                                                                            \
    do {                                                                                                               \
      const cudaError_t e = ( call );                                                                                  \
      if ( e != cudaSuccess )                                                                                          \
        throw std::runtime_error( std::string( #call ) + ": " + cudaGetErrorString( e ) );                             \
    } while ( 0 )
#endif

namespace fxg {

  // ---------------------------------------------------------------- where the tables live
  struct Arena {
    virtual ~Arena() = default;
    virtual const void* place( const void* data, std::size_t bytes ) = 0;
    template <class T>
    const T* put( const std::vector<T>& v ) {
      return static_cast<const T*>( place( v.data(), v.size() * sizeof( T ) ) );
    }
  };

  struct HostArena : Arena {
    std::vector<std::unique_ptr<char[]>> blocks;
    const void* place( const void* data, std::size_t bytes ) override {
      blocks.emplace_back( new char[bytes + 64] );
      std::memcpy( blocks.back().get(), data, bytes );
      return blocks.back().get();
    }
  };

#if defined( __CUDACC__ )
  struct DeviceArena : Arena {
    std::vector<void*> blocks;
    ~DeviceArena() override {
      for ( void* p : blocks ) cudaFree( p );
    }
    const void* place( const void* data, std::size_t bytes ) override {
      void* p = nullptr;
      FXG_CHECK( cudaMalloc( &p, bytes + 64 ) );
      FXG_CHECK( cudaMemcpy( p, data, bytes, cudaMemcpyHostToDevice ) );
      blocks.push_back( p );
      return p;
    }
  };
#endif

  // ---------------------------------------------------------------- the map
  struct MapTables {
    int                 nx = 0, ny = 0, nz = 0;
    double              inv[3]{}, low[3]{}, scale_to_tesla = 1;
    std::vector<double> grid, cubic; // three blocks Bx, By, Bz; x fastest
    std::size_t         points() const { return static_cast<std::size_t>( nx ) * ny * nz; }
  };

  inline MapTables read_map_tables( const std::string& folder ) {
    const fx::Meta meta = fx::read_meta( folder + "/meta" );
    MapTables      m;
    m.nx = static_cast<int>( meta.integer( "nx" ) );
    m.ny = static_cast<int>( meta.integer( "ny" ) );
    m.nz = static_cast<int>( meta.integer( "nz" ) );
    const char* letters[3] = { "x", "y", "z" };
    for ( int a = 0; a < 3; ++a ) {
      m.inv[a] = meta.number( std::string( "inverse_cell_size_" ) + letters[a] );
      m.low[a] = meta.number( std::string( "lowest_corner_" ) + letters[a] );
    }
    m.scale_to_tesla = meta.number( "scale_to_tesla" );
    m.grid           = fx::read_f64( folder + "/grid.f64" );
    if ( meta.integer( "has_cubic" ) ) m.cubic = fx::read_f64( folder + "/cubic.f64" );
    return m;
  }

  template <class R>
  std::vector<Quad<R>> side_by_side( const std::vector<double>& three, std::size_t points ) {
    std::vector<Quad<R>> q( points );
    for ( std::size_t i = 0; i < points; ++i )
      q[i] = Quad<R>{ { static_cast<R>( three[i] ), static_cast<R>( three[points + i] ),
                        static_cast<R>( three[2 * points + i] ), R( 0 ) } };
    return q;
  }

  template <class R>
  CubicField<R> make_cubic( const MapTables& m, Arena& arena ) {
    if ( m.cubic.empty() ) throw std::runtime_error( "the map has no cubic coefficients" );
    CubicField<R> f;
    f.c  = arena.put( side_by_side<R>( m.cubic, m.points() ) );
    f.nx = m.nx, f.ny = m.ny, f.nz = m.nz;
    for ( int a = 0; a < 3; ++a ) f.inv[a] = static_cast<R>( m.inv[a] ), f.low[a] = static_cast<R>( m.low[a] );
    return f;
  }

  template <class R>
  LinearField<R> make_linear( const MapTables& m, Arena& arena ) {
    LinearField<R> f;
    f.b  = arena.put( side_by_side<R>( m.grid, m.points() ) );
    f.nx = m.nx, f.ny = m.ny, f.nz = m.nz;
    for ( int a = 0; a < 3; ++a ) f.inv[a] = static_cast<R>( m.inv[a] ), f.low[a] = static_cast<R>( m.low[a] );
    f.scale = static_cast<R>( m.scale_to_tesla );
    return f;
  }

  // ---------------------------------------------------------------- networks
  struct Shape {
    int inputs = 0, width = 0, depth = 0, outputs = 0;
    std::string text() const {
      return std::to_string( inputs ) + " -> " + std::to_string( depth ) + " x " + std::to_string( width ) + " -> " +
             std::to_string( outputs );
    }
  };

  struct Layers {
    Shape                            shape;
    std::vector<std::vector<double>> W, b; // out x in, row by row
  };

  inline Layers read_layers( const std::string& folder, const fx::Meta& meta ) {
    Layers    L;
    const int layers = static_cast<int>( meta.integer( "layers" ) );
    if ( layers < 2 || layers > MOST_LAYERS ) throw std::runtime_error( folder + ": unexpected number of layers" );
    for ( int k = 0; k < layers; ++k ) {
      std::istringstream shape( meta.text( "layer_" + std::to_string( k ) ) );
      int                n_out = 0, n_in = 0;
      shape >> n_out >> n_in;
      L.W.push_back( fx::read_f64( folder + "/W" + std::to_string( k ) + ".f64" ) );
      L.b.push_back( fx::read_f64( folder + "/b" + std::to_string( k ) + ".f64" ) );
      if ( L.W.back().size() != static_cast<std::size_t>( n_in ) * n_out ||
           L.b.back().size() != static_cast<std::size_t>( n_out ) )
        throw std::runtime_error( "a layer of " + folder + " has the wrong size" );
      if ( k == 0 ) L.shape.inputs = n_in, L.shape.width = n_out;
      if ( k > 0 && k < layers - 1 && ( n_out != L.shape.width || n_in != L.shape.width ) )
        throw std::runtime_error( folder + ": hidden layers of unequal width" );
      if ( k == layers - 1 ) L.shape.outputs = n_out;
    }
    L.shape.depth = layers - 1;
    return L;
  }

  template <class R>
  Weights<R> place_layers( const Layers& L, Arena& arena ) {
    Weights<R> w;
    w.layers = static_cast<int>( L.W.size() );
    for ( int k = 0; k < w.layers; ++k ) {
      w.W[k]   = arena.put( std::vector<R>( L.W[k].begin(), L.W[k].end() ) );
      w.b[k]   = arena.put( std::vector<R>( L.b[k].begin(), L.b[k].end() ) );
      w.out[k] = static_cast<int>( L.b[k].size() );
      w.in[k]  = static_cast<int>( L.W[k].size() / L.b[k].size() );
    }
    return w;
  }

  // the parts of a chain that are not the field and not the weights
  template <class R, class Field, int IN, int W, int DEPTH, bool ROLLED>
  void fill_chain( Chain<R, Field, IN, W, DEPTH, ROLLED>& c, const std::string& folder, const fx::Meta& meta, const Layers& L,
                   Arena& arena, int samples ) {
    c.net         = place_layers<R>( L, arena );
    const auto in = fx::read_f64( folder + "/scale_of_inputs.f64" );
    for ( int i = 0; i < 5; ++i ) c.scale_of_inputs[i] = static_cast<R>( in.at( i ) );
    c.straight_line = meta.text( "output_form" ) == "straight_line_plus_scaled_correction";
    c.per_track     = meta.text( "scale" ) == "per_track";
    for ( int i = 0; i < 4; ++i ) c.scale_of_outputs[i] = R( 1 );
    if ( !c.per_track ) {
      const auto out = fx::read_f64( folder + "/scale_of_outputs.f64" );
      for ( int i = 0; i < 4; ++i ) c.scale_of_outputs[i] = static_cast<R>( out.at( i ) );
    }
    c.summed                     = meta.text( "end_state" ) == "summed_from_the_stages";
    c.sweeps_inside              = static_cast<int>( meta.integer( "sweeps_inside" ) );
    c.steps                      = static_cast<int>( meta.integer( "number_of_steps" ) );
    c.stages                     = static_cast<int>( meta.integer( "number_of_stages" ) );
    c.emitted                    = static_cast<int>( meta.integer( "states_emitted" ) );
    c.first_plane                = static_cast<R>( meta.number( "first_plane_mm" ) );
    c.step_length                = static_cast<R>( meta.number( "step_length_mm" ) );
    c.middle_of_start_planes     = static_cast<R>( meta.number( "middle_of_start_planes_mm" ) );
    c.half_range_of_start_planes = static_cast<R>( meta.number( "half_range_of_start_planes_mm" ) );
    c.samples_of_the_scale       = samples;
    const auto nodes = fx::read_f64( folder + "/nodes.f64" ), weights = fx::read_f64( folder + "/weights.f64" ),
               matrix = fx::read_f64( folder + "/stage_matrix.f64" );
    if ( c.stages > MOST_STAGES || L.shape.outputs != 4 * c.emitted )
      throw std::runtime_error( folder + ": the layout does not fit" );
    for ( int j = 0; j < c.stages; ++j ) c.nodes[j] = static_cast<R>( nodes.at( j ) ), c.weights[j] = static_cast<R>( weights.at( j ) );
    for ( int j = 0; j < c.stages * c.stages; ++j ) c.stage_matrix[j] = static_cast<R>( matrix.at( j ) );
  }

  // the path network (family 4): read_path_network of experiments/accuracy_vs_speed/cpp/path_network.h
  template <class R, class Field, int IN, int W, int DEPTH, bool ROLLED>
  void fill_path( PathNetwork<R, Field, IN, W, DEPTH, ROLLED>& p, const std::string& folder, const fx::Meta& meta,
                  const Layers& L, Arena& arena ) {
    p.net         = place_layers<R>( L, arena );
    const auto in = fx::read_f64( folder + "/scale_of_inputs.f64" );
    for ( int i = 0; i < 5; ++i ) p.scale_of_inputs[i] = static_cast<R>( in.at( i ) );
    p.steps          = static_cast<int>( meta.integer( "number_of_steps" ) );
    p.stages         = static_cast<int>( meta.integer( "number_of_stages" ) );
    p.first_plane    = static_cast<R>( meta.number( "first_plane_mm" ) );
    p.step_length    = static_cast<R>( meta.number( "step_length_mm" ) );
    p.length         = static_cast<R>( meta.number( "length_mm" ) );
    const auto b     = fx::read_f64( folder + "/weights.f64" );
    const auto plane = fx::read_f64( folder + "/stage_planes.f64" );
    const int  M     = p.steps * p.stages;
    if ( p.stages > MOST_PATH_STAGES || L.shape.outputs != 4 * M || static_cast<int>( plane.size() ) != M ||
         static_cast<int>( b.size() ) != p.stages )
      throw std::runtime_error( folder + ": the layout does not fit" );
    for ( int i = 0; i < p.stages; ++i ) p.weights[i] = static_cast<R>( b[i] );
    if ( M <= MOST_PATH_PLANES ) {
      for ( int j = 0; j < M; ++j ) p.planes[j] = static_cast<R>( plane[j] );
    } else {
      p.far_planes = arena.put( std::vector<R>( plane.begin(), plane.end() ) );
    }
  }

  // ---------------------------------------------------------------- corrections
  inline int number_of_terms( int degree ) {
    int n = 0;
    for ( int a = 0; a <= degree; ++a )
      for ( int b = 0; b <= degree - a; ++b )
        for ( int c = 0; c <= degree - a - b; ++c )
          for ( int d = 0; d <= degree - a - b - c; ++d ) n += degree - a - b - c - d + 1;
    return n;
  }

  template <class R>
  Polynomial<R> make_polynomial( const std::string& folder, const fx::Meta& meta, Arena& arena ) {
    Polynomial<R> p;
    p.degree = static_cast<int>( meta.integer( "degree" ) );
    if ( p.degree < 1 || p.degree > HIGHEST_DEGREE ) throw std::runtime_error( "degree out of range" );
    p.terms         = number_of_terms( p.degree );
    const auto in   = fx::read_f64( folder + "/scale_of_inputs.f64" );
    const auto coef = fx::read_f64( folder + "/coefficients.f64" );
    if ( coef.size() != 4 * static_cast<std::size_t>( p.terms ) ) throw std::runtime_error( "the coefficients do not fit" );
    for ( int j = 0; j < 5; ++j ) p.inverse_scale[j] = static_cast<R>( 1.0 / in.at( j ) );
    for ( int k = 0; k <= HIGHEST_DEGREE; ++k ) {
      p.first[k]  = static_cast<R>( ( 2.0 * k + 1.0 ) / ( k + 1.0 ) );
      p.second[k] = static_cast<R>( k / ( k + 1.0 ) );
    }
    p.coefficients = arena.put( std::vector<R>( coef.begin(), coef.end() ) );
    return p;
  }

  template <class R, int IN, int W, int DEPTH, bool ROLLED>
  NetworkCorrection<R, IN, W, DEPTH, ROLLED> make_network_correction( const std::string& folder, const fx::Meta& meta,
                                                              const Layers& L, Arena& arena ) {
    NetworkCorrection<R, IN, W, DEPTH, ROLLED> n;
    n.net         = place_layers<R>( L, arena );
    const auto in = fx::read_f64( folder + "/scale_of_inputs.f64" );
    for ( int j = 0; j < 5; ++j ) n.inverse_scale_of_inputs[j] = static_cast<R>( 1.0 / in.at( j ) );
    const auto out = fx::read_f64( folder + "/scale_of_outputs.f64" );
    for ( int c = 0; c < 4; ++c ) n.scale_of_outputs[c] = static_cast<R>( out.at( c ) );
    n.times_qop = meta.integer( "times_qop" ) != 0;
    if ( n.times_qop ) n.inverse_scale_of_qop = static_cast<R>( 1.0 / meta.number( "scale_of_qop" ) );
    if ( L.shape.outputs != 4 ) throw std::runtime_error( folder + ": a correction has four outputs" );
    return n;
  }

  // the start of a corrected method
  template <class R, class Field, class Correction>
  void fill_start( Corrected<R, Field, Correction>& m, const fx::Meta& meta, const Field& field, double z0, double z1 ) {
    m.z0 = static_cast<R>( z0 );
    m.z1 = static_cast<R>( z1 );
    if ( std::abs( meta.number( "first_plane_mm" ) - z0 ) > 1e-9 || std::abs( meta.number( "last_plane_mm" ) - z1 ) > 1e-9 )
      throw std::runtime_error( "a correction for other planes" );
    const std::string start = meta.text( "start" );
    m.integrator.field      = field;
    if ( start == "none" ) {
      m.steps = -1;
    } else if ( start == "straight_line" ) {
      m.steps = 0;
    } else if ( start == "nystrom" ) {
      m.steps = static_cast<int>( meta.integer( "steps" ) );
      if ( m.steps + 1 > MOST_PLANES ) throw std::runtime_error( "too many steps" );
      m.integrator.steps = m.steps;
      for ( int i = 0; i <= m.steps; ++i ) m.integrator.planes[i] = static_cast<R>( z0 + i * ( ( z1 - z0 ) / m.steps ) );
    } else {
      throw std::runtime_error( "unknown start " + start );
    }
  }

  // ---------------------------------------------------------------- HLT1 tables
  inline AllenUTT make_allen_utt( const fx::AllenUTT& source, Arena& arena, float polarity ) {
    AllenUTT    u;
    const auto& p = source.params;
    u.t           = { arena.put( p.x00 ), arena.put( p.x10 ), arena.put( p.x01 ), arena.put( p.tx00 ),
                      arena.put( p.tx10 ), arena.put( p.tx01 ), arena.put( p.y00 ), arena.put( p.y10 ),
                      arena.put( p.y01 ), arena.put( p.ty00 ), arena.put( p.ty10 ), arena.put( p.ty01 ) };
    for ( int i = 0; i < 19; ++i ) u.META[i] = source.UTT_META[i];
    u.polarity = polarity;
    return u;
  }

} // namespace fxg
