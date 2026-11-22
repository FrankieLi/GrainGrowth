// xdm_mesh: tetrahedral meshing of 3D grain-label images with CGAL 6.
//
// Port of Frankie Li's XDM_Mesh/MeshGenerator.cpp (CGAL 3.5.1, 2010-2013) to CGAL 6.2.
// Each custom feature of the old code maps to a CGAL 6 facility (see docs/PORT_NOTES.md):
//   * protecting balls on triple/quad junctions (XDM_Data::MakeBndPoints,
//     XDM_make_mesh_3)            -> Detect_features_in_image + polyline protection,
//                                    or user polylines (--features-file), e.g. smoothed ones
//   * trilinear label-indicator interpolation (XDM_Data::TrilinearLabelInterpolation)
//                                 -> CGAL labelled trilinear interpolation (default)
//   * grain-centroid seed points (MakeTopologyPreservingPoints)
//                                 -> --init centroid (initial_points), or --init image
//                                    (Construct_initial_points_labeled_image)
//   * facets with all vertices on boundaries (BYB::Facet_on_surface_or_edge_criterion)
//                                 -> facet_topology
//   * binary c3t3 I/O (the CGAL 3.5.1 I/O patch) -> CGAL::IO::save_binary_file
//   * BndID_2_GrainID / GrainID2CellIDMap text maps -> <out>.patches.tsv
// New in CGAL 6 and exposed here: Gaussian label weights (smooth surfaces),
// ODT/Lloyd/perturb/exude optimizers.
//
// Usage: xdm_mesh --input labels.inr --out runs/x/mesh [options]   (xdm_mesh --help)

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Image_3.h>
#include <CGAL/Labeled_mesh_domain_3.h>
#include <CGAL/Mesh_complex_3_in_triangulation_3.h>
#include <CGAL/Mesh_criteria_3.h>
#include <CGAL/Mesh_domain_with_polyline_features_3.h>
#include <CGAL/Mesh_triangulation_3.h>
#include <CGAL/make_mesh_3.h>
#include <CGAL/refine_mesh_3.h>
#include <CGAL/optimize_mesh_3.h>
#include <CGAL/Mesh_3/Detect_features_in_image.h>
#include <CGAL/Mesh_3/Construct_initial_points_labeled_image.h>
#include <CGAL/IO/File_medit.h>
#include <CGAL/IO/File_binary_mesh_3.h>
#include <CGAL/Real_timer.h>

#include <array>
#include <filesystem>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using K = CGAL::Exact_predicates_inexact_constructions_kernel;
using Image_domain = CGAL::Labeled_mesh_domain_3<K>;
using Mesh_domain = CGAL::Mesh_domain_with_polyline_features_3<Image_domain>;
using Tr = CGAL::Mesh_triangulation_3<Mesh_domain, CGAL::Default, CGAL::Sequential_tag>::type;
using C3t3 = CGAL::Mesh_complex_3_in_triangulation_3<Tr>;
using Mesh_criteria = CGAL::Mesh_criteria_3<Tr>;
using Point_3 = K::Point_3;
using Polyline = std::vector<Point_3>;
namespace params = CGAL::parameters;

struct Options {
  std::string input, out = "mesh";
  // legacy .dx input (MeshGenerator.cpp prompts): interior dims and voxel size
  int dx_nx = 0, dx_ny = 0, dx_nz = 0;
  double dx_fx = 1, dx_fy = 1, dx_fz = 1;
  std::string features = "detect";   // none | detect | file
  std::string features_file;
  std::string init = "image";        // none | image | centroid
  std::string weights_file;          // uint8 label weights (.inr), see python/ggm/weights.py
  double edge_size = 0, edge_min = 0;
  double facet_angle = 25, facet_size = 0, facet_distance = 0;
  int facet_topology = 0;            // 0 default, 1 on surface, 2 on same patch
  double cell_ratio = 3, cell_size = 0;
  double odt = 0, lloyd = 0, perturb = 0, exude = 0;   // seconds; 0 = off
  double rel_error = 1e-6;
  unsigned seed = 0;                 // random seed for the domain (reproducible runs)
  bool medit = true, binary = true;
};

static void usage() {
  std::cout <<
    "xdm_mesh --input <labels.inr|labels.dx> --out <prefix> [options]\n"
    "  sizes are in the image's physical units (mm for ggm volumes);\n"
    "  0 means 'not set'. Defaults scale with the largest voxel side h.\n"
    "  --dx-dims nx ny nz --dx-voxel fx fy fz   legacy .dx input (interior dims)\n"
    "  --features none|detect|file  [--features-file polylines.txt]\n"
    "  --init none|image|centroid   seeds per grain (centroid = original XDM)\n"
    "  --weights w.inr     Gaussian label weights (uint8), made by scripts/make_weights.py\n"
    "  --edge-size e  --edge-min e\n"
    "  --facet-angle a  --facet-size s  --facet-distance d  --facet-topology 0|1|2\n"
    "  --cell-ratio r  --cell-size s\n"
    "  --odt t --lloyd t --perturb t --exude t   optimizer time limits (s)\n"
    "  --seed n            random seed (default 0)\n"
    "  --no-medit --no-binary\n";
}

static Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(2); }
      return argv[++i];
    };
    auto num = [&]() { return std::stod(next()); };
    if (a == "--help" || a == "-h") { usage(); std::exit(0); }
    else if (a == "--input") o.input = next();
    else if (a == "--out") o.out = next();
    else if (a == "--dx-dims") { o.dx_nx = std::stoi(next()); o.dx_ny = std::stoi(next()); o.dx_nz = std::stoi(next()); }
    else if (a == "--dx-voxel") { o.dx_fx = num(); o.dx_fy = num(); o.dx_fz = num(); }
    else if (a == "--features") o.features = next();
    else if (a == "--features-file") { o.features_file = next(); o.features = "file"; }
    else if (a == "--init") o.init = next();
    else if (a == "--weights") o.weights_file = next();
    else if (a == "--edge-size") o.edge_size = num();
    else if (a == "--edge-min") o.edge_min = num();
    else if (a == "--facet-angle") o.facet_angle = num();
    else if (a == "--facet-size") o.facet_size = num();
    else if (a == "--facet-distance") o.facet_distance = num();
    else if (a == "--facet-topology") o.facet_topology = std::stoi(next());
    else if (a == "--cell-ratio") o.cell_ratio = num();
    else if (a == "--cell-size") o.cell_size = num();
    else if (a == "--odt") o.odt = num();
    else if (a == "--lloyd") o.lloyd = num();
    else if (a == "--perturb") o.perturb = num();
    else if (a == "--exude") o.exude = num();
    else if (a == "--rel-error") o.rel_error = num();
    else if (a == "--seed") o.seed = unsigned(std::stoul(next()));
    else if (a == "--no-medit") o.medit = false;
    else if (a == "--no-binary") o.binary = false;
    else { std::cerr << "unknown option " << a << "\n"; usage(); std::exit(2); }
  }
  if (o.input.empty()) { usage(); std::exit(2); }
  return o;
}

// Legacy reader (XDM_Mesh_IO.h::ReadDxFile): whitespace-separated grain IDs, x fastest,
// interior nx*ny*nz values. The old code padded one voxel of -1 around the volume; here
// the padding is label 0 (outside), which is CGAL's value_outside.
static CGAL::Image_3 read_dx(const Options& o) {
  std::ifstream is(o.input);
  if (!is) { std::cerr << "cannot open " << o.input << "\n"; std::exit(1); }
  const int nx = o.dx_nx + 2, ny = o.dx_ny + 2, nz = o.dx_nz + 2;
  CGAL::_image* im = CGAL::_createImage(nx, ny, nz, 1, o.dx_fx, o.dx_fy, o.dx_fz, 4, CGAL::WK_FIXED, CGAL::SGN_SIGNED);
  auto* data = static_cast<std::int32_t*>(im->data);
  std::fill(data, data + std::size_t(nx) * ny * nz, 0);
  for (int k = 1; k < nz - 1; ++k)
    for (int j = 1; j < ny - 1; ++j)
      for (int i = 1; i < nx - 1; ++i) {
        int v; is >> v;
        data[(std::size_t(k) * ny + j) * nx + i] = v < 0 ? 0 : v;
      }
  return CGAL::Image_3(im);
}

// Polylines file: one polyline per line, "n x1 y1 z1 x2 y2 z2 ..." (CGAL's .polylines.txt)
static std::vector<Polyline> read_polylines(const std::string& fn) {
  std::vector<Polyline> out;
  std::ifstream is(fn);
  if (!is) { std::cerr << "cannot open " << fn << "\n"; std::exit(1); }
  std::string line;
  while (std::getline(is, line)) {
    std::istringstream ss(line);
    std::size_t n;
    if (!(ss >> n)) continue;
    Polyline p;
    for (std::size_t i = 0; i < n; ++i) { double x, y, z; ss >> x >> y >> z; p.emplace_back(x, y, z); }
    if (p.size() >= 2) out.push_back(std::move(p));
  }
  return out;
}

static void write_polylines(const std::string& fn, const std::vector<Polyline>& pl) {
  std::ofstream os(fn);
  os.precision(10);
  for (const auto& p : pl) {
    os << p.size();
    for (const auto& q : p) os << ' ' << q.x() << ' ' << q.y() << ' ' << q.z();
    os << '\n';
  }
}

// Original XDM seeding: one interior point at each grain's voxel centroid, kept only if
// the centroid voxel belongs to that grain (the old code did not check this; a
// non-convex grain could get a seed outside itself).
template <typename Word>
static std::vector<std::tuple<K::Weighted_point_3, int, Mesh_domain::Index>>
centroid_seeds(const CGAL::Image_3& img) {
  const std::size_t nx = img.xdim(), ny = img.ydim(), nz = img.zdim();
  const Word* d = static_cast<const Word*>(img.data());
  std::map<long, std::array<double, 4>> acc;
  for (std::size_t k = 0; k < nz; ++k)
    for (std::size_t j = 0; j < ny; ++j)
      for (std::size_t i = 0; i < nx; ++i) {
        long v = static_cast<long>(d[(k * ny + j) * nx + i]);
        if (v == 0) continue;
        auto& a = acc[v];
        a[0] += i; a[1] += j; a[2] += k; a[3] += 1;
      }
  std::vector<std::tuple<K::Weighted_point_3, int, Mesh_domain::Index>> seeds;
  for (auto& [v, a] : acc) {
    std::size_t i = std::size_t(std::lround(a[0] / a[3])), j = std::size_t(std::lround(a[1] / a[3])),
                k = std::size_t(std::lround(a[2] / a[3]));
    if (static_cast<long>(d[(k * ny + j) * nx + i]) != v) continue;
    // small fixed offset so a seed never sits exactly on the image lattice, where
    // surface intersection points also land (CGAL asserts on duplicate points)
    Point_3 p(img.tx() + (i + 0.0123) * img.vx(), img.ty() + (j + 0.0171) * img.vy(),
              img.tz() + (k + 0.0137) * img.vz());
    seeds.emplace_back(K::Weighted_point_3(p, 0), 3, Mesh_domain::Index(int(v)));
  }
  return seeds;
}

static double min_dihedral_deg(const Tr::Cell_handle& c) {
  std::array<Point_3, 4> p;
  for (int i = 0; i < 4; ++i) p[i] = c->vertex(i)->point().point();
  double best = 180;
  static const int E[6][4] = {{0,1,2,3},{0,2,1,3},{0,3,1,2},{1,2,0,3},{1,3,0,2},{2,3,0,1}};
  for (auto& e : E) {
    auto ax = p[e[1]] - p[e[0]];
    auto n1 = CGAL::cross_product(ax, p[e[2]] - p[e[0]]);
    auto n2 = CGAL::cross_product(ax, p[e[3]] - p[e[0]]);
    double c0 = n1 * n2 / std::sqrt(n1.squared_length() * n2.squared_length());
    c0 = std::max(-1.0, std::min(1.0, c0));
    best = std::min(best, std::acos(c0) * 180.0 / M_PI);
  }
  return best;
}

// Plain binary mesh for the Python evaluator (python/ggm/xmesh.py):
// "XMESH001", u64 nv, ntet, ntri, nedge; f64[nv*3]; i32[ntet*5] (4 ids + subdomain);
// i32[ntri*5] (3 ids + label a + label b); i32[nedge*2]
static void write_xmesh(const std::string& fn, const C3t3& c3t3) {
  const Tr& tr = c3t3.triangulation();
  std::map<Tr::Vertex_handle, std::int32_t> id;
  std::vector<double> V;
  auto vid = [&](Tr::Vertex_handle v) {
    auto it = id.find(v);
    if (it != id.end()) return it->second;
    std::int32_t n = std::int32_t(id.size());
    id[v] = n;
    auto p = tr.point(v).point();
    V.push_back(p.x()); V.push_back(p.y()); V.push_back(p.z());
    return n;
  };
  std::vector<std::int32_t> T, F, E;
  for (auto c : c3t3.cells_in_complex()) {
    for (int i = 0; i < 4; ++i) T.push_back(vid(c->vertex(i)));
    T.push_back(int(c3t3.subdomain_index(c)));
  }
  for (auto f : c3t3.facets_in_complex()) {
    for (int i = 1; i < 4; ++i) F.push_back(vid(f.first->vertex((f.second + i) & 3)));
    auto sp = c3t3.surface_patch_index(f);
    F.push_back(int(sp.first)); F.push_back(int(sp.second));
  }
  for (auto e : c3t3.edges_in_complex()) {
    E.push_back(vid(e.first->vertex(e.second)));
    E.push_back(vid(e.first->vertex(e.third)));
  }
  std::ofstream os(fn, std::ios::binary);
  os.write("XMESH001", 8);
  std::uint64_t n[4] = {V.size() / 3, T.size() / 5, F.size() / 5, E.size() / 2};
  os.write(reinterpret_cast<const char*>(n), sizeof n);
  os.write(reinterpret_cast<const char*>(V.data()), V.size() * sizeof(double));
  os.write(reinterpret_cast<const char*>(T.data()), T.size() * 4);
  os.write(reinterpret_cast<const char*>(F.data()), F.size() * 4);
  os.write(reinterpret_cast<const char*>(E.data()), E.size() * 4);
}

int main(int argc, char** argv) {
  std::cout << std::unitbuf;
  Options o = parse(argc, argv);
  {
    auto parent = std::filesystem::path(o.out).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream probe(o.out + ".stats.json");
    if (!probe) { std::cerr << "cannot write to " << o.out << "\n"; return 1; }
  }
  CGAL::Real_timer timer; timer.start();

  CGAL::Image_3 image;
  if (o.input.size() > 3 && o.input.substr(o.input.size() - 3) == ".dx") {
    if (o.dx_nx <= 0) { std::cerr << ".dx input needs --dx-dims\n"; return 2; }
    image = read_dx(o);
  } else if (!image.read(o.input)) {
    std::cerr << "cannot read image " << o.input << "\n"; return 1;
  }
  const double h = std::max({image.vx(), image.vy(), image.vz()});
  std::cout << "image " << image.xdim() << "x" << image.ydim() << "x" << image.zdim()
            << " voxel " << image.vx() << "," << image.vy() << "," << image.vz() << "\n";

  // Defaults, in units of the largest voxel side h
  if (o.edge_size == 0) o.edge_size = 2 * h;
  if (o.facet_size == 0) o.facet_size = 2 * h;
  if (o.facet_distance == 0) o.facet_distance = 0.5 * h;
  if (o.cell_size == 0) o.cell_size = 4 * h;
  // Protecting balls can shrink without end where junction lines run close together
  // (common with anisotropic voxels); a minimum edge size guarantees termination.
  if (o.edge_min == 0) o.edge_min = 0.25 * std::min({image.vx(), image.vy(), image.vz()});
  if (o.edge_min < 0) o.edge_min = 0;   // --edge-min -1: no minimum

  // Features (triple and quad junction lines)
  std::vector<Polyline> features;
  CGAL::Image_3 weights;
  const bool use_w = !o.weights_file.empty();
  if (use_w && !weights.read(o.weights_file)) {
    std::cerr << "cannot read weights " << o.weights_file << "\n"; return 1;
  }
  if (o.features == "detect") {
    features = use_w
      ? CGAL::Mesh_3::Detect_features_in_image().operator()<Point_3>(image, weights)
      : CGAL::Mesh_3::Detect_features_in_image().operator()<Point_3>(image);
  } else if (o.features == "file") {
    features = read_polylines(o.features_file);
  }
  std::cout << "features: " << features.size() << " polylines (" << timer.time() << " s)\n";

  CGAL::Random rng(o.seed);
  CGAL::get_default_random() = CGAL::Random(o.seed);
  auto domain = [&]() {
    if (use_w)
      return Mesh_domain::create_labeled_image_mesh_domain(
        image, params::weights(weights).relative_error_bound(o.rel_error).p_rng(&rng)
                      .input_features(std::cref(features)));
    return Mesh_domain::create_labeled_image_mesh_domain(
      image, params::relative_error_bound(o.rel_error).p_rng(&rng).input_features(std::cref(features)));
  }();

  auto topo = o.facet_topology == 1 ? CGAL::FACET_VERTICES_ON_SURFACE
            : o.facet_topology == 2 ? CGAL::FACET_VERTICES_ON_SAME_SURFACE_PATCH
                                    : CGAL::FACET_VERTICES_ON_SURFACE;
  auto cp = params::facet_angle(o.facet_angle).facet_size(o.facet_size)
              .facet_distance(o.facet_distance).facet_topology(topo)
              .cell_radius_edge_ratio(o.cell_ratio).cell_size(o.cell_size)
              .edge_size(o.edge_size);
  Mesh_criteria criteria = o.edge_min > 0 ? Mesh_criteria(cp.edge_min_size(o.edge_min))
                                          : Mesh_criteria(cp);

  C3t3 c3t3;
  // Refinement only; optimizers run afterwards as separate CGAL calls so they can be
  // switched at run time (CGAL time_limit(0) means "no limit", so 0 here means "off").
  auto run = [&](auto init_np) {
    return CGAL::make_mesh_3<C3t3>(domain, criteria,
                                   init_np.no_odt().no_lloyd().no_perturb().no_exude());
  };

  if (o.init == "centroid") {
    std::vector<std::tuple<K::Weighted_point_3, int, Mesh_domain::Index>> seeds;
    CGAL_IMAGE_IO_CASE(image.image(), seeds = centroid_seeds<Word>(image););
    std::cout << "centroid seeds: " << seeds.size() << "\n";
    c3t3 = run(params::initial_points(std::cref(seeds)));
  } else if (o.init == "image") {
    c3t3 = run(params::initial_points_generator(
      CGAL::Construct_initial_points_labeled_image<C3t3, Mesh_domain>(image, domain)));
  } else {
    c3t3 = run(params::default_values());
  }
  const double t_refine = timer.time();
  std::cout << "refined: " << c3t3.number_of_cells_in_complex() << " cells (" << t_refine << " s)\n";
  if (o.odt > 0)     CGAL::odt_optimize_mesh_3(c3t3, domain, params::time_limit(o.odt));
  if (o.lloyd > 0)   CGAL::lloyd_optimize_mesh_3(c3t3, domain, params::time_limit(o.lloyd));
  if (o.perturb > 0) CGAL::perturb_mesh_3(c3t3, domain, params::time_limit(o.perturb));
  if (o.exude > 0)   CGAL::exude_mesh_3(c3t3, params::time_limit(o.exude));
  const double t_mesh = timer.time();

  // Stats
  double min_dih = 180, mean_dih = 0; std::size_t n_sliver5 = 0, nc = 0;
  std::set<int> subdomains;
  for (auto c : c3t3.cells_in_complex()) {
    double d = min_dihedral_deg(c);
    min_dih = std::min(min_dih, d); mean_dih += d; ++nc;
    if (d < 5) ++n_sliver5;
    subdomains.insert(int(c3t3.subdomain_index(c)));
  }
  std::map<std::pair<int, int>, std::size_t> patches;
  for (auto f : c3t3.facets_in_complex()) {
    auto sp = c3t3.surface_patch_index(f);
    ++patches[{int(sp.first), int(sp.second)}];
  }

  write_xmesh(o.out + ".xmesh", c3t3);
  write_polylines(o.out + ".features.polylines.txt", features);
  {
    std::ofstream os(o.out + ".patches.tsv");
    os << "label_a\tlabel_b\tn_facets\n";
    for (auto& [k, n] : patches) os << k.first << '\t' << k.second << '\t' << n << '\n';
  }
  if (o.medit) { std::ofstream os(o.out + ".mesh"); CGAL::IO::write_MEDIT(os, c3t3); }
  if (o.binary) { std::ofstream os(o.out + ".binary.cgal", std::ios::binary); CGAL::IO::save_binary_file(os, c3t3); }

  std::ofstream js(o.out + ".stats.json");
  js << "{\n"
     << "  \"input\": \"" << o.input << "\",\n"
     << "  \"voxel\": [" << image.vx() << ", " << image.vy() << ", " << image.vz() << "],\n"
     << "  \"features\": \"" << o.features << "\", \"n_polylines\": " << features.size() << ",\n"
     << "  \"init\": \"" << o.init << "\", \"weights\": \"" << o.weights_file << "\",\n"
     << "  \"edge_size\": " << o.edge_size << ", \"edge_min\": " << o.edge_min << ",\n"
     << "  \"facet_angle\": " << o.facet_angle << ", \"facet_size\": " << o.facet_size
     << ", \"facet_distance\": " << o.facet_distance << ", \"facet_topology\": " << o.facet_topology << ",\n"
     << "  \"cell_ratio\": " << o.cell_ratio << ", \"cell_size\": " << o.cell_size << ",\n"
     << "  \"odt\": " << o.odt << ", \"lloyd\": " << o.lloyd << ", \"perturb\": " << o.perturb
     << ", \"exude\": " << o.exude << ",\n"
     << "  \"n_vertices\": " << c3t3.triangulation().number_of_vertices() << ",\n"
     << "  \"n_cells\": " << c3t3.number_of_cells_in_complex() << ",\n"
     << "  \"n_facets\": " << c3t3.number_of_facets_in_complex() << ",\n"
     << "  \"n_edges\": " << c3t3.number_of_edges_in_complex() << ",\n"
     << "  \"n_subdomains\": " << subdomains.size() << ", \"n_patches\": " << patches.size() << ",\n"
     << "  \"min_dihedral_deg\": " << min_dih << ", \"mean_min_dihedral_deg\": " << (nc ? mean_dih / nc : 0)
     << ", \"n_dihedral_below_5\": " << n_sliver5 << ",\n"
     << "  \"seconds_mesh\": " << t_mesh << ", \"seconds_total\": " << timer.time() << "\n}\n";
  std::cout << "cells " << c3t3.number_of_cells_in_complex() << ", subdomains " << subdomains.size()
            << ", min dihedral " << min_dih << ", " << timer.time() << " s\n";
  return 0;
}
