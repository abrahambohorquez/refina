// pybind11 binding of mbk_r.h (Jensen & Jeppesen, MIT; see LICENSE.txt in this folder) for REFINA.
//
// min_cut(src, dst, cap_fwd, cap_rev, n_nodes, S, T, timings=False)
//   Same arrays as refina.dinic.min_cut. Arc k joins src[k] -> dst[k] with capacity cap_fwd[k] and the reverse arc
//   has capacity cap_rev[k]. Arcs touching S or T become terminal capacities (an arc into S or out of T is
//   irrelevant to the flow and is dropped). Returns (flow, side) with side a bool array, True = source side;
//   with timings=True also a dict with the seconds spent building the graph, in init+maxflow, and in decoding.
//   Nodes that end in neither search tree are put on the source side, so the cut is a minimum cut but not
//   necessarily the same one as Dinic's; compare energies, not labels, when there are ties.
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

// mbk_r.h uses REIMPLS_PACKED but does not define it (upstream defines it in util.h, which mbk_r.h does not include).
// Same definition as upstream's util.h.
#ifndef REIMPLS_PACKED
#ifdef __clang__
#define REIMPLS_PACKED __attribute__((packed))
#else
#define REIMPLS_PACKED
#endif
#endif

#include "mbk_r.h"

namespace py = pybind11;
using Clock = std::chrono::steady_clock;

template <class ArcIdx, class NodeIdx>
static py::tuple run(const py::array_t<int64_t, py::array::c_style | py::array::forcecast> &src,
                     const py::array_t<int64_t, py::array::c_style | py::array::forcecast> &dst,
                     const py::array_t<double, py::array::c_style | py::array::forcecast> &cf,
                     const py::array_t<double, py::array::c_style | py::array::forcecast> &cr,
                     int64_t nn, int64_t S, int64_t T, bool timings) {
    using G = reimpls::Graph2<double, double, double, ArcIdx, NodeIdx>;
    const int64_t E = src.shape(0);
    const int64_t *ps = src.data(), *pd = dst.data();
    const double *pf = cf.data(), *pr = cr.data();
    const int64_t N = nn - 2;                       // graph nodes besides S and T
    auto id = [&](int64_t v) -> NodeIdx { return (NodeIdx)(v - (v > S) - (v > T)); };

    py::array_t<bool> side(nn);
    bool *out = side.mutable_data();
    double flow = 0, t_build = 0, t_solve = 0, t_dec = 0;
    {
        py::gil_scoped_release release;
        auto t0 = Clock::now();
        int64_t nterm = 0;
        for (int64_t k = 0; k < E; ++k) if (ps[k] == S || ps[k] == T || pd[k] == S || pd[k] == T) ++nterm;
        G g((size_t)N, (size_t)(E - nterm));
        g.add_node((size_t)N);
        for (int64_t k = 0; k < E; ++k) {
            int64_t a = ps[k], b = pd[k];
            if (a == S && b == T) { flow += pf[k]; continue; }      // direct S -> T arc
            if (a == T && b == S) { flow += pr[k]; continue; }
            if (a == S) g.add_tweights(id(b), pf[k], 0.0);
            else if (b == S) g.add_tweights(id(a), pr[k], 0.0);
            else if (b == T) g.add_tweights(id(a), 0.0, pf[k]);
            else if (a == T) g.add_tweights(id(b), 0.0, pr[k]);
            else g.add_edge(id(a), id(b), pf[k], pr[k], false);
        }
        auto t1 = Clock::now();
        g.init_maxflow();                            // commented out inside maxflow(); must be called first
        flow += g.maxflow();
        auto t2 = Clock::now();
        for (int64_t v = 0; v < nn; ++v) {
            if (v == S) out[v] = true;
            else if (v == T) out[v] = false;
            else out[v] = g.what_segment(id(v), G::SOURCE) == G::SOURCE;
        }
        auto t3 = Clock::now();
        t_build = std::chrono::duration<double>(t1 - t0).count();
        t_solve = std::chrono::duration<double>(t2 - t1).count();
        t_dec = std::chrono::duration<double>(t3 - t2).count();
    }
    if (!timings) return py::make_tuple(flow, side);
    py::dict d;
    d["convert"] = t_build; d["solve"] = t_solve; d["decode"] = t_dec;
    return py::make_tuple(flow, side, d);
}

static py::tuple min_cut(py::array_t<int64_t, py::array::c_style | py::array::forcecast> src,
                         py::array_t<int64_t, py::array::c_style | py::array::forcecast> dst,
                         py::array_t<double, py::array::c_style | py::array::forcecast> cf,
                         py::array_t<double, py::array::c_style | py::array::forcecast> cr,
                         int64_t n_nodes, int64_t S, int64_t T, bool timings) {
    if (src.ndim() != 1 || src.shape(0) != dst.shape(0) || src.shape(0) != cf.shape(0) || src.shape(0) != cr.shape(0))
        throw std::invalid_argument("src, dst, cap_fwd and cap_rev must be 1-D arrays of the same length");
    if (S == T || S < 0 || T < 0 || S >= n_nodes || T >= n_nodes)
        throw std::invalid_argument("invalid source/sink index");
    const int64_t E = src.shape(0);
    // each edge is two arcs; mbk_r.h checks arcs.size() against the index type, so pick 64-bit indices when needed
    const int64_t lim = (int64_t)std::numeric_limits<int32_t>::max() - 16;
    if (n_nodes < lim && 2 * E < lim)
        return run<int32_t, int32_t>(src, dst, cf, cr, n_nodes, S, T, timings);
    return run<int64_t, int64_t>(src, dst, cf, cr, n_nodes, S, T, timings);
}

PYBIND11_MODULE(_mbk_ext, m) {
    m.doc() = "Boykov-Kolmogorov max-flow (mbk_r.h, Jensen & Jeppesen, MIT) for REFINA";
    m.def("min_cut", &min_cut, py::arg("src"), py::arg("dst"), py::arg("cap_fwd"), py::arg("cap_rev"),
          py::arg("n_nodes"), py::arg("S"), py::arg("T"), py::arg("timings") = false);
}
