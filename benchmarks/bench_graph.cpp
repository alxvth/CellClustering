/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Compares two graph representations under the same BGL operations:
//   AdjListGraph: boost::adjacency_list (the former BGraph)
//   VecGraph:     std::vector<EdgeList> + graph_boost_adaptor.hpp

// The adaptor must be included BEFORE louvain_clustering.hpp / leiden_clustering.hpp (two-phase lookup).
#include "graph_boost_adaptor.hpp"

#include "cellclustering/types.hpp"

#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/louvain_clustering.hpp>

#include "leiden_clustering.hpp"

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

namespace {
    using namespace cellclustering;

    using AdjListGraph = boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS, boost::no_property,
                                               boost::property<boost::edge_weight_t, DistanceType>>;
    using VecGraph     = cellclustering::Graph; // std::vector<EdgeList>

    // ------------------------------------------------------------------ input
    // Undirected weighted graph as a deduplicated strict lower triangle (row > col).
    struct EdgeInput {
        std::size_t n = 0;
        IndexPairList edges;
        std::vector<DistanceType> weights;
    };

    // Planted-partition kNN-like graph: each vertex picks k neighbours, ~90% from its own cluster.
    EdgeInput makeInput(const std::size_t n, const std::size_t k = 15, const std::size_t nClusters = 10) {
        std::mt19937_64 rng(1234);
        std::uniform_real_distribution<DistanceType> weightDist(0.01, 1.0);
        std::bernoulli_distribution intraCluster(0.9);
        std::uniform_int_distribution<IndexType> anyVertex(0, n - 1);
        std::uniform_int_distribution<IndexType> clusterMember(0, n / nClusters - 1);

        struct Entry {
            IndexType hi, lo;
            DistanceType w;
        };
        std::vector<Entry> entries;
        entries.reserve(n * k);

        for (IndexType u = 0; u < n; ++u) {
            const IndexType cluster = u % nClusters;
            for (std::size_t j = 0; j < k; ++j) {
                IndexType v = intraCluster(rng) ? cluster + nClusters * clusterMember(rng) : anyVertex(rng);
                if (v >= n || v == u)
                    continue;
                entries.push_back({std::max(u, v), std::min(u, v), weightDist(rng)});
            }
        }

        std::ranges::sort(entries,
                          [](const Entry& a, const Entry& b) { return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo; });
        const auto dup =
            std::ranges::unique(entries, [](const Entry& a, const Entry& b) { return a.hi == b.hi && a.lo == b.lo; });
        entries.erase(dup.begin(), dup.end());

        EdgeInput in;
        in.n = n;
        in.edges.reserve(entries.size());
        in.weights.reserve(entries.size());
        for (const auto& e : entries) {
            in.edges.emplace_back(e.hi, e.lo);
            in.weights.push_back(e.w);
        }
        return in;
    }

    // ------------------------------------------------------------------ per-type helpers
    template <typename G> G build(const EdgeInput& in);

    template <> AdjListGraph build<AdjListGraph>(const EdgeInput& in) {
        return AdjListGraph(in.edges.begin(), in.edges.end(), in.weights.begin(), in.n);
    }

    template <> VecGraph build<VecGraph>(const EdgeInput& in) {
        VecGraph g(in.n);
        for (std::size_t i = 0; i < in.edges.size(); ++i) {
            const auto [u, v]    = in.edges[i];
            const DistanceType w = in.weights[i];
            g[u].emplace_back(v, w);
            if (u != v) // self-loops are stored once
                g[v].emplace_back(u, w);
        }
        return g;
    }

    auto weights(const AdjListGraph& g) {
        return boost::get(boost::edge_weight, g);
    }

    WeightMap weights(const VecGraph&) {
        return {};
    }

    // ------------------------------------------------------------------ operations
    template <typename G> DistanceType sumEdgeWeights(const G& g) {
        const auto wmap  = weights(g);
        DistanceType sum = 0;
        for (auto [it, end] = boost::edges(g); it != end; ++it)
            sum += get(wmap, *it);
        return sum;
    }

    template <typename G> DistanceType sumWeightedDegrees(const G& g) {
        const auto wmap  = weights(g);
        DistanceType sum = 0;
        for (auto [vi, vend] = boost::vertices(g); vi != vend; ++vi)
            for (auto [ei, eend] = boost::out_edges(*vi, g); ei != eend; ++ei)
                sum += get(wmap, *ei);
        return sum;
    }

    template <typename G> double louvain(const G& g) {
        std::vector<IndexType> comm(boost::num_vertices(g));
        auto cmap = boost::make_iterator_property_map(comm.begin(), boost::get(boost::vertex_index, g));
        std::mt19937_64 gen(42);
        return boost::louvain_clustering(g, cmap, weights(g), gen, boost::newman_and_girvan{}, 1e-6, 1e-6);
    }

    template <typename G> double leiden(const G& g) {
        std::vector<IndexType> comm(boost::num_vertices(g));
        auto cmap = boost::make_iterator_property_map(comm.begin(), boost::get(boost::vertex_index, g));
        std::mt19937_64 gen(42);
        return boost::leiden_clustering(g, cmap, weights(g), gen, boost::newman_and_girvan{}, 0.01);
    }

    template <typename G> const char* typeName();
    template <> const char* typeName<AdjListGraph>() {
        return "adjacency_list";
    }
    template <> const char* typeName<VecGraph>() {
        return "vector<EdgeList>";
    }

} // namespace

TEST_CASE("Both graph representations agree", "[benchmark]") {
    const EdgeInput in   = makeInput(5'000);
    const AdjListGraph a = build<AdjListGraph>(in);
    const VecGraph v     = build<VecGraph>(in);

    REQUIRE(boost::num_vertices(a) == boost::num_vertices(v));
    REQUIRE(boost::num_edges(a) == boost::num_edges(v));
    REQUIRE(sumEdgeWeights(a) == Catch::Approx(sumEdgeWeights(v)));
    REQUIRE(sumWeightedDegrees(a) == Catch::Approx(sumWeightedDegrees(v)));
    // Iteration order differs between the types, so Louvain/Leiden may land in a different local optimum.
    REQUIRE(louvain(a) > 0.0);
    REQUIRE(louvain(v) > 0.0);
    REQUIRE(leiden(a) > 0.0);
    REQUIRE(leiden(v) > 0.0);
}

TEMPLATE_TEST_CASE("Graph representation benchmarks", "[benchmark]", AdjListGraph, VecGraph) {
    const std::size_t n   = GENERATE(10'000, 50'000);
    const EdgeInput in    = makeInput(n);
    const TestType graph  = build<TestType>(in);
    const std::string tag = std::string(typeName<TestType>()) + " n=" + std::to_string(n) + ": ";

    BENCHMARK(tag + "construct") {
        return build<TestType>(in);
    };

    BENCHMARK(tag + "edges() + weight") {
        return sumEdgeWeights(graph);
    };

    BENCHMARK(tag + "out_edges() weighted degree") {
        return sumWeightedDegrees(graph);
    };

    BENCHMARK(tag + "louvain_clustering") {
        return louvain(graph);
    };

    BENCHMARK(tag + "leiden_clustering") {
        return leiden(graph);
    };
}
