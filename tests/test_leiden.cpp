#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cellclustering/leiden.hpp"
#include "cellclustering/options.hpp"
#include "cellclustering/phenograph.hpp"
#include "cellclustering/types.hpp"

// Includes graph_boost_adaptor.hpp, which must precede every Boost.Graph header (two-phase lookup).
#include "test_utils.hpp"

#include <boost/graph/adjacency_list.hpp>

#include "leiden_clustering.hpp"

using Catch::Approx;
using namespace cellclustering;

namespace {

    using test::WEdge;
    using AdjListGraph = boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS, boost::no_property,
                                               boost::property<boost::edge_weight_t, DistanceType>>;

    // ---------------------------------------------------------------- graph construction
    // Both representations from the same undirected edge list (self-loops and parallel edges allowed).
    template <typename G> G build(std::size_t n, const std::vector<WEdge>& es);

    template <> Graph build<Graph>(const std::size_t n, const std::vector<WEdge>& es) {
        return test::undirectedGraph(n, es);
    }

    template <> AdjListGraph build<AdjListGraph>(const std::size_t n, const std::vector<WEdge>& es) {
        AdjListGraph g(n);
        for (const auto& [a, b, w] : es)
            boost::add_edge(a, b, w, g);
        return g;
    }

    auto weights(const AdjListGraph& g) {
        return boost::get(boost::edge_weight, g);
    }

    WeightMap weights(const Graph&) {
        return {};
    }

    struct Clustering {
        double Q = 0;
        std::vector<IndexType> communities;
    };

    template <typename G, typename QualityFunction = boost::newman_and_girvan>
    Clustering leiden(const G& g, const std::uint64_t seed, const double theta = 0.01, const int nIterations = -1,
                      QualityFunction f = QualityFunction{}) {
        Clustering c;
        c.communities.resize(boost::num_vertices(g));
        auto cmap = boost::make_iterator_property_map(c.communities.begin(), boost::get(boost::vertex_index, g));
        std::mt19937_64 gen(seed);
        c.Q = boost::leiden_clustering(g, cmap, weights(g), gen, f, theta, nIterations);
        return c;
    }

    template <typename G>
    Clustering leidenCpm(const G& g, const double gamma, const std::uint64_t seed, const double theta = 0.01,
                         const int nIterations = -1) {
        return leiden(g, seed, theta, nIterations, boost::constant_potts_model{gamma});
    }

    template <typename G>
    Clustering leidenRb(const G& g, const double gamma, const std::uint64_t seed, const double theta = 0.01,
                        const int nIterations = -1) {
        return leiden(g, seed, theta, nIterations, boost::reichardt_bornholdt{gamma});
    }

    // ---------------------------------------------------------------- independent checks
    // Newman-Girvan modularity straight from the edge list (a self-loop adds 2w to its vertex's degree).
    double modularityOf(const std::size_t n, const std::vector<WEdge>& es, const std::vector<IndexType>& c) {
        std::vector<double> degree(n, 0.0);
        std::map<IndexType, double> internal, total;
        double twoM = 0.0;
        for (const auto& [a, b, w] : es) {
            degree[a] += w;
            degree[b] += w;
            twoM += 2 * w;
            if (c[a] == c[b])
                internal[c[a]] += 2 * w;
        }
        if (twoM == 0.0)
            return 0.0;
        for (std::size_t i = 0; i < n; ++i)
            total[c[i]] += degree[i];
        double q = 0.0;
        for (const auto& [label, tot] : total)
            q += internal[label] / twoM - (tot / twoM) * (tot / twoM);
        return q;
    }

    // RB (configuration null model) straight from the edge list, summed over ordered vertex pairs:
    // sum_ij (A_ij - gamma k_i k_j / 2m) delta(c_i, c_j) = sum_c [2 e_c - gamma * K_c^2 / 2m]
    // (a self-loop counts once in e_c and m, twice in its vertex's degree).
    double rbOf(const std::size_t n, const std::vector<WEdge>& es, const std::vector<IndexType>& c,
                const double gamma) {
        std::vector<double> degree(n, 0.0);
        std::map<IndexType, double> total;
        double m = 0.0, q = 0.0;
        for (const auto& [a, b, w] : es) {
            degree[a] += w;
            degree[b] += w;
            m += w;
            if (c[a] == c[b])
                q += 2.0 * w;
        }
        if (m == 0.0)
            return 0.0;
        for (std::size_t i = 0; i < n; ++i)
            total[c[i]] += degree[i];
        for (const auto& [label, tot] : total)
            q -= gamma * tot * tot / (2.0 * m);
        return q;
    }

    double totalWeight(const std::vector<WEdge>& es) {
        double m = 0.0;
        for (const auto& [a, b, w] : es)
            m += w;
        return m;
    }

    // CPM straight from the edge list: sum_c [e_c - gamma * binom(n_c, 2)] (a self-loop counts once in e_c).
    double cpmOf(const std::size_t n, const std::vector<WEdge>& es, const std::vector<IndexType>& c,
                 const double gamma) {
        std::map<IndexType, double> size;
        for (std::size_t i = 0; i < n; ++i)
            size[c[i]] += 1.0;
        double q = 0.0;
        for (const auto& [a, b, w] : es)
            if (c[a] == c[b])
                q += w;
        for (const auto& [label, s] : size)
            q -= gamma * s * (s - 1.0) / 2.0;
        return q;
    }

    // True if every community induces a connected subgraph (edges with positive weight only).
    bool communitiesConnected(const std::size_t n, const std::vector<WEdge>& es, const std::vector<IndexType>& c) {
        std::vector<std::size_t> parent(n);
        std::iota(parent.begin(), parent.end(), std::size_t(0));
        auto find = [&](std::size_t x) {
            while (parent[x] != x)
                x = parent[x] = parent[parent[x]];
            return x;
        };
        for (const auto& [a, b, w] : es)
            if (w > 0 && c[a] == c[b])
                parent[find(a)] = find(b);

        std::map<IndexType, std::size_t> root; // community -> root of its first vertex
        for (std::size_t i = 0; i < n; ++i) {
            const auto [it, inserted] = root.emplace(c[i], find(i));
            if (!inserted && it->second != find(i))
                return false;
        }
        return true;
    }

    // Largest quality increase from moving one vertex to a neighbouring community or to a new,
    // empty one (<= 0 if no single-vertex move improves the partition).
    // quality(partition) computes the quality; modularity by default.
    template <typename Quality>
    double bestSingleVertexMove(const std::size_t n, const std::vector<WEdge>& es, const std::vector<IndexType>& c,
                                Quality quality) {
        std::vector<std::vector<IndexType>> neighbours(n);
        for (const auto& [a, b, w] : es) {
            neighbours[a].push_back(b);
            neighbours[b].push_back(a);
        }
        const double q0          = quality(c);
        const IndexType newLabel = c.empty() ? 0 : *std::ranges::max_element(c) + 1;
        double best              = -std::numeric_limits<double>::infinity();
        std::vector<IndexType> moved(c);
        for (std::size_t v = 0; v < n; ++v) {
            std::vector<IndexType> targets{newLabel};
            for (const IndexType u : neighbours[v])
                targets.push_back(c[u]);
            std::ranges::sort(targets);
            const auto [first, last] = std::ranges::unique(targets);
            targets.erase(first, last);
            for (const IndexType target : targets) {
                if (target == c[v])
                    continue;
                moved[v] = target;
                best     = std::max(best, quality(moved) - q0);
            }
            moved[v] = c[v];
        }
        return best;
    }

    double bestSingleVertexMove(const std::size_t n, const std::vector<WEdge>& es, const std::vector<IndexType>& c) {
        return bestSingleVertexMove(n, es, c, [&](const std::vector<IndexType>& p) { return modularityOf(n, es, p); });
    }

    // Labels are exactly 0..C-1
    bool contiguousLabels(const std::vector<IndexType>& c) {
        if (c.empty())
            return true;
        return *std::ranges::max_element(c) + 1 == test::nDistinct(c);
    }

    // ---------------------------------------------------------------- test graphs
    // Each vertex picks k neighbours, a fraction pIntra of them inside its own cluster (u % nClusters).
    std::vector<WEdge> plantedPartition(const std::size_t n, const std::size_t nClusters, const std::size_t k,
                                        const double pIntra, const std::uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<DistanceType> weightDist(0.1, 1.0);
        std::bernoulli_distribution intra(pIntra);
        std::uniform_int_distribution<IndexType> anyVertex(0, n - 1);
        std::uniform_int_distribution<IndexType> clusterMember(0, n / nClusters - 1);

        std::map<std::pair<IndexType, IndexType>, DistanceType> edges;
        for (IndexType u = 0; u < n; ++u)
            for (std::size_t j = 0; j < k; ++j) {
                const IndexType v = intra(rng) ? u % nClusters + nClusters * clusterMember(rng) : anyVertex(rng);
                if (v < n && v != u)
                    edges.emplace(std::pair{std::max(u, v), std::min(u, v)}, weightDist(rng));
            }

        std::vector<WEdge> es;
        for (const auto& [uv, w] : edges)
            es.emplace_back(uv.first, uv.second, w);
        return es;
    }

    // nCliques cliques of `size` vertices (weight 1), consecutive cliques joined by one edge in a ring.
    std::vector<WEdge> ringOfCliques(const std::size_t nCliques, const std::size_t size) {
        std::vector<WEdge> es;
        for (std::size_t c = 0; c < nCliques; ++c) {
            for (std::size_t i = 0; i < size; ++i)
                for (std::size_t j = 0; j < i; ++j)
                    es.emplace_back(c * size + i, c * size + j, 1.0);
            es.emplace_back(c * size, ((c + 1) % nCliques) * size + 1, 1.0);
        }
        return es;
    }

    // Two cliques of `size` vertices (weight 1) joined by a single weak bridge (weight 0.1).
    std::vector<WEdge> twoCliqueEdges(const std::size_t size) {
        std::vector<WEdge> es;
        for (std::size_t c = 0; c < 2; ++c)
            for (std::size_t i = 0; i < size; ++i)
                for (std::size_t j = 0; j < i; ++j)
                    es.emplace_back(c * size + i, c * size + j, 1.0);
        es.emplace_back(size, 0, 0.1);
        return es;
    }

    // Two cliques of `size` vertices (weight 1) joined by `nBridges` disjoint edges of weight 1.
    std::vector<WEdge> bridgedCliqueEdges(const std::size_t size, const std::size_t nBridges) {
        std::vector<WEdge> es;
        for (std::size_t c = 0; c < 2; ++c)
            for (std::size_t i = 0; i < size; ++i)
                for (std::size_t j = 0; j < i; ++j)
                    es.emplace_back(c * size + i, c * size + j, 1.0);
        for (std::size_t b = 0; b < nBridges; ++b)
            es.emplace_back(b, size + b, 1.0);
        return es;
    }

    Graph twoCliques(const std::size_t size, const std::size_t extraVertices = 0) {
        return test::undirectedGraph(2 * size + extraVertices, twoCliqueEdges(size));
    }

} // namespace

// ==================================================================== boost::leiden_clustering

TEMPLATE_TEST_CASE("leiden_clustering on planted partitions", "[leiden]", AdjListGraph, Graph) {
    const std::uint64_t seed = GENERATE(1u, 2u, 3u, 4u, 5u);
    const std::size_t n      = 400;
    const auto es            = plantedPartition(n, 8, 8, 0.8, seed);
    const TestType g         = build<TestType>(n, es);

    const Clustering r = leiden(g, seed);

    REQUIRE(r.communities.size() == n);
    CHECK(contiguousLabels(r.communities));
    CHECK(communitiesConnected(n, es, r.communities));
    CHECK(r.Q == Approx(modularityOf(n, es, r.communities)).margin(1e-9));
    CHECK(r.Q > 0.5);
}

TEMPLATE_TEST_CASE("leiden_clustering recovers a ring of cliques", "[leiden]", AdjListGraph, Graph) {
    const double theta         = GENERATE(0.01, 0.0, 1.0); // 0: greedy refinement
    const std::size_t nCliques = 8;
    const std::size_t size     = 5;
    const std::size_t n        = nCliques * size;
    const auto es              = ringOfCliques(nCliques, size);
    const TestType g           = build<TestType>(n, es);

    const Clustering r = leiden(g, 7, theta);

    std::vector<IndexType> planted(n);
    for (std::size_t i = 0; i < n; ++i)
        planted[i] = i / size;

    CHECK(test::samePartition(r.communities, planted));
    CHECK(r.Q == Approx(modularityOf(n, es, planted)).margin(1e-9));
}

TEMPLATE_TEST_CASE("leiden_clustering handles self-loops and parallel edges", "[leiden]", AdjListGraph, Graph) {
    const std::size_t size = 6;
    const std::size_t n    = 2 * size;
    auto es                = twoCliqueEdges(size);
    for (std::size_t i = 0; i < n; ++i)
        es.emplace_back(i, i, 0.5); // self-loops
    es.emplace_back(1, 2, 0.5);     // parallel edges
    es.emplace_back(size + 1, size + 2, 0.5);
    const TestType g = build<TestType>(n, es);

    const Clustering r = leiden(g, 3);

    REQUIRE(r.communities.size() == n);
    CHECK(test::nDistinct(r.communities) == 2);
    for (std::size_t i = 1; i < size; ++i) {
        CHECK(r.communities[i] == r.communities[0]);
        CHECK(r.communities[size + i] == r.communities[size]);
    }
    CHECK(r.Q == Approx(modularityOf(n, es, r.communities)).margin(1e-9));
}

TEMPLATE_TEST_CASE("leiden_clustering edge cases", "[leiden]", AdjListGraph, Graph) {
    SECTION("graph without vertices") {
        const TestType g   = build<TestType>(0, {});
        const Clustering r = leiden(g, 1);
        CHECK(r.communities.empty());
        CHECK(r.Q == 0.0);
    }

    SECTION("graph without edges: every vertex alone") {
        const TestType g   = build<TestType>(4, {});
        const Clustering r = leiden(g, 1);
        CHECK(r.communities == std::vector<IndexType>{0, 1, 2, 3});
        CHECK(r.Q == 0.0);
    }

    SECTION("single edge: both endpoints together, isolated vertex alone") {
        const std::vector<WEdge> es{{0, 1, 2.0}};
        const TestType g   = build<TestType>(3, es);
        const Clustering r = leiden(g, 1);
        CHECK(r.communities == std::vector<IndexType>{0, 0, 1});
        CHECK(r.Q == Approx(modularityOf(3, es, r.communities)).margin(1e-12));
    }
}

TEMPLATE_TEST_CASE("leiden_clustering iterated until stable leaves no improving single-vertex move", "[leiden]",
                   AdjListGraph, Graph) {
    // Sparse and weakly clustered, so that there are many vertices on community boundaries
    const std::uint64_t seed = GENERATE(1u, 2u, 3u, 4u, 5u);
    const std::size_t n      = 200;
    const auto es            = plantedPartition(n, 5, 4, 0.5, seed);
    const TestType g         = build<TestType>(n, es);

    const Clustering r = leiden(g, seed, 0.01, -1);

    CHECK(bestSingleVertexMove(n, es, r.communities) <= 1e-10);
    CHECK(communitiesConnected(n, es, r.communities));
    CHECK(r.Q == Approx(modularityOf(n, es, r.communities)).margin(1e-9));
}

TEMPLATE_TEST_CASE("leiden_clustering: more iterations never lower the quality", "[leiden]", AdjListGraph, Graph) {
    // The first iteration draws the same random numbers whatever n_iterations is, and every further
    // iteration starts from the previous result, so Q can only go up.
    const std::uint64_t seed = GENERATE(1u, 2u, 3u, 4u, 5u);
    const std::size_t n      = 300;
    const auto es            = plantedPartition(n, 6, 4, 0.5, seed);
    const TestType g         = build<TestType>(n, es);

    const Clustering once   = leiden(g, seed, 0.01, 1);
    const Clustering twice  = leiden(g, seed, 0.01, 2);
    const Clustering stable = leiden(g, seed, 0.01, -1);

    CHECK(twice.Q >= once.Q - 1e-12);
    CHECK(stable.Q >= twice.Q - 1e-12);
    for (const Clustering* r : {&once, &twice, &stable}) {
        CHECK(contiguousLabels(r->communities));
        CHECK(communitiesConnected(n, es, r->communities));
        CHECK(r->Q == Approx(modularityOf(n, es, r->communities)).margin(1e-9));
    }
}

TEST_CASE("leiden_clustering is reproducible for a fixed generator", "[leiden]") {
    const std::size_t n = 300;
    const auto es       = plantedPartition(n, 6, 8, 0.7, 11);
    const Graph g       = build<Graph>(n, es);

    const Clustering a = leiden(g, 42);
    const Clustering b = leiden(g, 42);
    CHECK(a.communities == b.communities);
    CHECK(a.Q == b.Q);
}

TEST_CASE("leiden_clustering agrees across graph representations", "[leiden]") {
    const auto es        = twoCliqueEdges(10);
    const Graph v        = build<Graph>(20, es);
    const AdjListGraph a = build<AdjListGraph>(20, es);

    const Clustering rv = leiden(v, 5);
    const Clustering ra = leiden(a, 5);
    CHECK(test::samePartition(rv.communities, ra.communities));
    CHECK(rv.Q == Approx(ra.Q).margin(1e-12));
}

// ==================================================================== boost::constant_potts_model

TEMPLATE_TEST_CASE("constant_potts_model quality and gain", "[leiden][cpm]", AdjListGraph, Graph) {
    const double gamma = 0.3;
    const boost::constant_potts_model f{gamma};

    SECTION("quality matches the definition, self-loop included") {
        const std::vector<WEdge> es{{0, 1, 2.0}, {1, 2, 1.0}, {2, 2, 0.5}, {2, 3, 1.0}, {3, 4, 0.25}};
        const TestType g = build<TestType>(5, es);
        for (const std::vector<IndexType>& c :
             {std::vector<IndexType>{0, 0, 1, 1, 2}, std::vector<IndexType>{0, 1, 2, 3, 4},
              std::vector<IndexType>{0, 0, 0, 0, 0}}) {
            const auto cmap = boost::make_iterator_property_map(c.begin(), boost::get(boost::vertex_index, g));
            CHECK(f.quality(g, cmap, weights(g)) == Approx(cpmOf(5, es, c, gamma)).margin(1e-12));
        }
        // {0,1}: 2 - 0.3; {2,3}: 0.5 + 1 - 0.3; {4}: 0
        const std::vector<IndexType> c{0, 0, 1, 1, 2};
        const auto cmap = boost::make_iterator_property_map(c.begin(), boost::get(boost::vertex_index, g));
        CHECK(f.quality(g, cmap, weights(g)) == Approx(2.9).margin(1e-12));
    }

    SECTION("gain is the quality change of moving a vertex out of its community and into another") {
        const std::size_t n = 60;
        const auto es       = plantedPartition(n, 4, 4, 0.6, 3);
        const TestType g    = build<TestType>(n, es);

        std::mt19937_64 rng(5);
        std::uniform_int_distribution<IndexType> label(0, 5);
        std::vector<IndexType> c(n);
        for (auto& l : c)
            l = label(rng);

        const IndexType alone = 6; // unused label
        for (std::size_t v = 0; v < n; ++v) {
            std::vector<IndexType> isolated(c);
            isolated[v]     = alone;
            const double q0 = cpmOf(n, es, isolated, gamma);
            for (IndexType target = 0; target < alone; ++target) {
                double w = 0.0, size = 0.0;
                for (const auto& [a, b, wt] : es)
                    if ((a == v && b != v && isolated[b] == target) || (b == v && a != v && isolated[a] == target))
                        w += wt;
                for (std::size_t u = 0; u < n; ++u)
                    size += (isolated[u] == target);

                const double tot_storage[1] = {size};
                const auto tot =
                    boost::make_iterator_property_map(tot_storage, boost::typed_identity_property_map<std::size_t>());
                const double gain = f.gain(tot, 1.0, std::size_t(0), w, 1.0);
                CHECK(gain == Approx(w - gamma * size).margin(1e-12));

                std::vector<IndexType> moved(isolated);
                moved[v] = target;
                CHECK(cpmOf(n, es, moved, gamma) - q0 == Approx(gain).margin(1e-9));
            }
        }
    }
}

TEMPLATE_TEST_CASE("leiden_clustering with CPM recovers a ring of cliques", "[leiden][cpm]", AdjListGraph, Graph) {
    const double theta         = GENERATE(0.01, 0.0, 1.0);
    const std::size_t nCliques = 8;
    const std::size_t size     = 5;
    const std::size_t n        = nCliques * size;
    const auto es              = ringOfCliques(nCliques, size);
    const TestType g           = build<TestType>(n, es);

    // Cliques have density 1, the ring between two cliques 1/25
    const Clustering r = leidenCpm(g, 0.5, 7, theta);

    std::vector<IndexType> planted(n);
    for (std::size_t i = 0; i < n; ++i)
        planted[i] = i / size;

    CHECK(test::samePartition(r.communities, planted));
    CHECK(r.Q == Approx(cpmOf(n, es, planted, 0.5)).margin(1e-9));
}

TEMPLATE_TEST_CASE("leiden_clustering with CPM uses node sizes on aggregate graphs", "[leiden][cpm]", AdjListGraph,
                   Graph) {
    // Merging the two 10-cliques gains 3 - gamma * 10 * 10. With node sizes lost in aggregation (each
    // aggregate node counted as size 1) it would gain 3 - gamma and the cliques would merge for any gamma < 3.
    const std::uint64_t seed = GENERATE(1u, 2u, 3u);
    const std::size_t size   = 10;
    const std::size_t n      = 2 * size;
    const auto es            = bridgedCliqueEdges(size, 3);
    const TestType g         = build<TestType>(n, es);

    std::vector<IndexType> planted(n);
    for (std::size_t i = 0; i < n; ++i)
        planted[i] = i / size;

    SECTION("gamma above the bridge density 3/100 keeps the cliques apart") {
        const Clustering r = leidenCpm(g, 0.1, seed);
        CHECK(test::samePartition(r.communities, planted));
        CHECK(r.Q == Approx(cpmOf(n, es, planted, 0.1)).margin(1e-9));
    }

    SECTION("gamma below it merges them") {
        const Clustering r = leidenCpm(g, 0.01, seed);
        CHECK(test::nDistinct(r.communities) == 1);
        CHECK(r.Q == Approx(cpmOf(n, es, r.communities, 0.01)).margin(1e-9));
    }
}

TEMPLATE_TEST_CASE("leiden_clustering with CPM: resolution extremes", "[leiden][cpm]", AdjListGraph, Graph) {
    const std::size_t size = 6;
    const std::size_t n    = 2 * size + 2; // two isolated vertices
    const auto es          = twoCliqueEdges(size);
    const TestType g       = build<TestType>(n, es);

    SECTION("gamma = 0: one community per connected component") {
        const Clustering r = leidenCpm(g, 0.0, 1);
        CHECK(test::nDistinct(r.communities) == 3);
        CHECK(r.communities[0] == r.communities[size]);
        CHECK(r.communities[n - 1] != r.communities[n - 2]);
        double total = 0.0;
        for (const auto& [a, b, w] : es)
            total += w;
        CHECK(r.Q == Approx(total).margin(1e-9));
    }

    SECTION("gamma above every edge weight: all singletons") {
        const Clustering r = leidenCpm(g, 1.5, 1);
        CHECK(test::nDistinct(r.communities) == n);
        CHECK(r.Q == Approx(0.0).margin(1e-12));
    }

    SECTION("graph without edges") {
        const TestType empty = build<TestType>(4, {});
        const Clustering r   = leidenCpm(empty, 0.5, 1);
        CHECK(r.communities == std::vector<IndexType>{0, 1, 2, 3});
        CHECK(r.Q == 0.0);
    }
}

TEMPLATE_TEST_CASE("leiden_clustering with CPM handles self-loops and parallel edges", "[leiden][cpm]", AdjListGraph,
                   Graph) {
    const std::size_t size = 6;
    const std::size_t n    = 2 * size;
    auto es                = twoCliqueEdges(size);
    for (std::size_t i = 0; i < n; ++i)
        es.emplace_back(i, i, 0.5);
    es.emplace_back(1, 2, 0.5);
    es.emplace_back(size + 1, size + 2, 0.5);
    const TestType g = build<TestType>(n, es);

    const Clustering r = leidenCpm(g, 0.3, 3);

    std::vector<IndexType> planted(n);
    for (std::size_t i = 0; i < n; ++i)
        planted[i] = i / size;
    CHECK(test::samePartition(r.communities, planted));
    CHECK(r.Q == Approx(cpmOf(n, es, r.communities, 0.3)).margin(1e-9));
}

TEMPLATE_TEST_CASE("leiden_clustering with CPM iterated until stable leaves no improving single-vertex move",
                   "[leiden][cpm]", AdjListGraph, Graph) {
    const std::uint64_t seed = GENERATE(1u, 2u, 3u, 4u, 5u);
    const double gamma       = GENERATE(0.02, 0.1);
    const std::size_t n      = 200;
    const auto es            = plantedPartition(n, 5, 4, 0.5, seed);
    const TestType g         = build<TestType>(n, es);

    const Clustering r = leidenCpm(g, gamma, seed);

    const auto cpm = [&](const std::vector<IndexType>& c) { return cpmOf(n, es, c, gamma); };
    CHECK(bestSingleVertexMove(n, es, r.communities, cpm) <= 1e-10);
    CHECK(communitiesConnected(n, es, r.communities));
    CHECK(contiguousLabels(r.communities));
    CHECK(r.Q == Approx(cpm(r.communities)).margin(1e-9));
}

TEMPLATE_TEST_CASE("leiden_clustering with CPM: more iterations never lower the quality", "[leiden][cpm]", AdjListGraph,
                   Graph) {
    const std::uint64_t seed = GENERATE(1u, 2u, 3u);
    const std::size_t n      = 300;
    const auto es            = plantedPartition(n, 6, 4, 0.5, seed);
    const TestType g         = build<TestType>(n, es);

    const Clustering once   = leidenCpm(g, 0.05, seed, 0.01, 1);
    const Clustering twice  = leidenCpm(g, 0.05, seed, 0.01, 2);
    const Clustering stable = leidenCpm(g, 0.05, seed, 0.01, -1);

    CHECK(twice.Q >= once.Q - 1e-12);
    CHECK(stable.Q >= twice.Q - 1e-12);
    for (const Clustering* r : {&once, &twice, &stable}) {
        CHECK(communitiesConnected(n, es, r->communities));
        CHECK(r->Q == Approx(cpmOf(n, es, r->communities, 0.05)).margin(1e-9));
    }
}

// ==================================================================== boost::reichardt_bornholdt

TEMPLATE_TEST_CASE("reichardt_bornholdt quality and gain", "[leiden][rb]", AdjListGraph, Graph) {
    SECTION("quality matches the definition, self-loop included; gamma = 1 is 2m * modularity") {
        const std::vector<WEdge> es{{0, 1, 2.0}, {1, 2, 1.0}, {2, 2, 0.5}, {2, 3, 1.0}, {3, 4, 0.25}};
        const TestType g = build<TestType>(5, es);
        for (const std::vector<IndexType>& c :
             {std::vector<IndexType>{0, 0, 1, 1, 2}, std::vector<IndexType>{0, 1, 2, 3, 4},
              std::vector<IndexType>{0, 0, 0, 0, 0}}) {
            const auto cmap = boost::make_iterator_property_map(c.begin(), boost::get(boost::vertex_index, g));
            for (const double gamma : {0.0, 0.5, 1.0, 3.0})
                CHECK(boost::reichardt_bornholdt{gamma}.quality(g, cmap, weights(g)) ==
                      Approx(rbOf(5, es, c, gamma)).margin(1e-12));
            CHECK(boost::reichardt_bornholdt{}.quality(g, cmap, weights(g)) ==
                  Approx(2.0 * totalWeight(es) * modularityOf(5, es, c)).margin(1e-12));
        }
        // m = 4.75, degrees 2, 3, 3, 1.25, 0.25. {0,1}: 4 - 25/9.5; {2,3}: 3 - 4.25^2/9.5; {4}: -0.25^2/9.5
        const std::vector<IndexType> c{0, 0, 1, 1, 2};
        const auto cmap = boost::make_iterator_property_map(c.begin(), boost::get(boost::vertex_index, g));
        CHECK(boost::reichardt_bornholdt{}.quality(g, cmap, weights(g)) ==
              Approx(7.0 - (25.0 + 4.25 * 4.25 + 0.0625) / 9.5).margin(1e-12));
    }

    SECTION("gain is half the quality change of moving a vertex out of its community and into another") {
        const double gamma = 1.7;
        const boost::reichardt_bornholdt f{gamma};
        const std::size_t n = 60;
        const auto es       = plantedPartition(n, 4, 4, 0.6, 3);
        const double m      = totalWeight(es);
        std::vector<double> degree(n, 0.0);
        for (const auto& [a, b, w] : es) {
            degree[a] += w;
            degree[b] += w;
        }

        std::mt19937_64 rng(5);
        std::uniform_int_distribution<IndexType> label(0, 5);
        std::vector<IndexType> c(n);
        for (auto& l : c)
            l = label(rng);

        const IndexType alone = 6; // unused label
        for (std::size_t v = 0; v < n; ++v) {
            std::vector<IndexType> isolated(c);
            isolated[v]     = alone;
            const double q0 = rbOf(n, es, isolated, gamma);
            for (IndexType target = 0; target < alone; ++target) {
                double w = 0.0, tot = 0.0;
                for (const auto& [a, b, wt] : es)
                    if ((a == v && b != v && isolated[b] == target) || (b == v && a != v && isolated[a] == target))
                        w += wt;
                for (std::size_t u = 0; u < n; ++u)
                    if (isolated[u] == target)
                        tot += degree[u];

                const double tot_storage[1] = {tot};
                const auto tot_map =
                    boost::make_iterator_property_map(tot_storage, boost::typed_identity_property_map<std::size_t>());
                const double gain = f.gain(tot_map, m, std::size_t(0), w, degree[v]);
                CHECK(gain == Approx(w - gamma * degree[v] * tot / (2.0 * m)).margin(1e-12));

                std::vector<IndexType> moved(isolated);
                moved[v] = target;
                CHECK(rbOf(n, es, moved, gamma) - q0 == Approx(2.0 * gain).margin(1e-9));
            }
        }
    }
}

TEMPLATE_TEST_CASE("leiden_clustering with RB at gamma = 1 reproduces modularity", "[leiden][rb]", AdjListGraph,
                   Graph) {
    // Same gains (bit for bit) and the same random numbers: the same partition, and H = 2m * Q.
    const std::uint64_t seed = GENERATE(1u, 2u, 3u, 4u, 5u);
    const std::size_t n      = 300;
    const auto es            = plantedPartition(n, 6, 4, 0.5, seed);
    const TestType g         = build<TestType>(n, es);

    const Clustering modularity = leiden(g, seed);
    const Clustering rb         = leidenRb(g, 1.0, seed);

    CHECK(rb.communities == modularity.communities);
    CHECK(rb.Q == Approx(2.0 * totalWeight(es) * modularity.Q).margin(1e-9));
    CHECK(rb.Q == Approx(rbOf(n, es, rb.communities, 1.0)).margin(1e-9));
}

TEMPLATE_TEST_CASE("leiden_clustering with RB: the resolution overcomes modularity's resolution limit", "[leiden][rb]",
                   AdjListGraph, Graph) {
    // Ring of 30 triangles: merging two neighbouring triangles gains 1 - gamma * 8 * 8 / 240, so modularity
    // (gamma = 1) merges them, while gamma = 5 keeps every triangle apart.
    const std::size_t nCliques = 30;
    const std::size_t size     = 3;
    const std::size_t n        = nCliques * size;
    const auto es              = ringOfCliques(nCliques, size);
    const TestType g           = build<TestType>(n, es);

    std::vector<IndexType> planted(n);
    for (std::size_t i = 0; i < n; ++i)
        planted[i] = i / size;

    const Clustering modularity = leiden(g, 7);
    CHECK(test::nDistinct(modularity.communities) < nCliques);

    const Clustering rb = leidenRb(g, 5.0, 7);
    CHECK(test::samePartition(rb.communities, planted));
    CHECK(rb.Q == Approx(rbOf(n, es, planted, 5.0)).margin(1e-9));

    const Clustering zero = leidenRb(g, 0.0, 7); // no penalty: the whole (connected) ring
    CHECK(test::nDistinct(zero.communities) == 1);
    CHECK(zero.Q == Approx(2.0 * totalWeight(es)).margin(1e-9));
}

TEMPLATE_TEST_CASE("leiden_clustering with RB iterated until stable leaves no improving single-vertex move",
                   "[leiden][rb]", AdjListGraph, Graph) {
    const std::uint64_t seed = GENERATE(1u, 2u, 3u, 4u, 5u);
    const double gamma       = GENERATE(0.5, 2.0);
    const std::size_t n      = 200;
    const auto es            = plantedPartition(n, 5, 4, 0.5, seed);
    const TestType g         = build<TestType>(n, es);

    const Clustering r = leidenRb(g, gamma, seed);

    const auto rb = [&](const std::vector<IndexType>& c) { return rbOf(n, es, c, gamma); };
    CHECK(bestSingleVertexMove(n, es, r.communities, rb) <= 1e-10);
    CHECK(communitiesConnected(n, es, r.communities));
    CHECK(contiguousLabels(r.communities));
    CHECK(r.Q == Approx(rb(r.communities)).margin(1e-9));
}

// ==================================================================== runLeiden

TEST_CASE("runLeiden on the reference affinity graph", "[leiden]") {
    Options opt                = test::makeOptions(1);
    opt.leidenParams.qTol      = 1e-3;
    opt.leidenParams.timeLimit = 2000;

    const Graph g             = test::fixedAffinity();
    const CommunitiesResult r = runLeiden(g, opt);

    CHECK(test::samePartition(r.communities, test::communities));
    CHECK(r.Q == Approx(test::kQLouvain).margin(1e-6));
    CHECK(r.Q == Approx(test::computeModularity(g, r.communities)).margin(1e-9));
    CHECK(r.runs >= 1);
}

TEST_CASE("runLeiden finds planted communities", "[leiden]") {
    const Options opt         = test::makeOptions(3);
    const Graph g             = twoCliques(12);
    const CommunitiesResult r = runLeiden(g, opt);

    REQUIRE(r.communities.size() == 24);
    CHECK(test::nDistinct(r.communities) == 2);
    for (std::size_t i = 1; i < 12; ++i) {
        CHECK(r.communities[i] == r.communities[0]);
        CHECK(r.communities[12 + i] == r.communities[12]);
    }
    CHECK(r.communities[0] != r.communities[12]);
    CHECK(r.Q > 0.4);
    CHECK(r.Q == Approx(test::computeModularity(g, r.communities)).margin(1e-9));
}

TEST_CASE("runLeiden with CPM", "[leiden][cpm]") {
    Options opt                 = test::makeOptions(3);
    opt.leidenParams.quality    = LeidenQuality::CPM;
    opt.leidenParams.resolution = 0.5;

    SECTION("finds planted communities") {
        const std::size_t size = 12;
        const auto es          = twoCliqueEdges(size);
        const Graph g          = test::undirectedGraph(2 * size, es);
        const auto r           = runLeiden(g, opt);

        std::vector<IndexType> planted(2 * size);
        for (std::size_t i = 0; i < planted.size(); ++i)
            planted[i] = i / size;
        CHECK(test::samePartition(r.communities, planted));
        CHECK(r.Q == Approx(cpmOf(2 * size, es, planted, 0.5)).margin(1e-9));
    }

    SECTION("the resolution changes the result, modularity does not see it") {
        const auto es = bridgedCliqueEdges(10, 3);
        const Graph g = test::undirectedGraph(20, es);

        opt.leidenParams.resolution = 0.01;
        CHECK(test::nDistinct(runLeiden(g, opt).communities) == 1);
        opt.leidenParams.resolution = 0.1;
        CHECK(test::nDistinct(runLeiden(g, opt).communities) == 2);

        opt.leidenParams.quality    = LeidenQuality::Modularity;
        const auto a                = runLeiden(g, opt);
        opt.leidenParams.resolution = 0.01;
        const auto b                = runLeiden(g, opt);
        CHECK(a.communities == b.communities);
        CHECK(a.Q == b.Q);
        CHECK(a.Q == Approx(test::computeModularity(g, a.communities)).margin(1e-9));
    }

    SECTION("reproducible for a fixed seed") {
        const Graph g               = test::undirectedGraph(300, plantedPartition(300, 6, 8, 0.7, 5));
        opt.leidenParams.resolution = 0.05;
        const auto a                = runLeiden(g, opt);
        const auto b                = runLeiden(g, opt);
        CHECK(a.communities == b.communities);
        CHECK(a.Q == b.Q);
    }
}

TEST_CASE("runLeiden with RB", "[leiden][rb]") {
    Options opt              = test::makeOptions(3);
    opt.leidenParams.quality = LeidenQuality::RB;

    SECTION("gamma = 1 gives the modularity partition") {
        const auto es = plantedPartition(300, 6, 8, 0.7, 5);
        const Graph g = test::undirectedGraph(300, es);

        // qTol = 0 makes the restart policy scale invariant, so both accept the same runs
        opt.leidenParams.qTol       = 0.0;
        opt.leidenParams.maxRuns    = 10;
        opt.leidenParams.resolution = 1.0;
        const auto rb               = runLeiden(g, opt);
        CHECK(rb.Q == Approx(rbOf(300, es, rb.communities, 1.0)).margin(1e-9));

        opt.leidenParams.quality = LeidenQuality::Modularity;
        const auto modularity    = runLeiden(g, opt);
        CHECK(rb.communities == modularity.communities);
        CHECK(rb.runs == modularity.runs);
        CHECK(rb.Q == Approx(2.0 * totalWeight(es) * modularity.Q).margin(1e-9));
    }

    SECTION("a larger gamma resolves small communities") {
        const auto es = ringOfCliques(30, 3);
        const Graph g = test::undirectedGraph(90, es);

        opt.leidenParams.resolution = 5.0;
        const auto r                = runLeiden(g, opt);
        std::vector<IndexType> planted(90);
        for (std::size_t i = 0; i < planted.size(); ++i)
            planted[i] = i / 3;
        CHECK(test::samePartition(r.communities, planted));
        CHECK(r.Q == Approx(rbOf(90, es, planted, 5.0)).margin(1e-9));
    }
}

TEST_CASE("runLeiden is reproducible for a fixed seed", "[leiden]") {
    const Options opt = test::makeOptions(99);
    const Graph g     = test::undirectedGraph(300, plantedPartition(300, 6, 8, 0.7, 5));
    const auto a      = runLeiden(g, opt);
    const auto b      = runLeiden(g, opt);
    CHECK(a.communities == b.communities);
    CHECK(a.Q == b.Q);
    CHECK(a.runs == b.runs);
}

TEST_CASE("runLeiden restart policy", "[leiden]") {
    const Graph g = twoCliques(8);

    SECTION("maxRuns caps the number of restarts") {
        Options opt              = test::makeOptions(5);
        opt.leidenParams.maxRuns = 3;
        const auto r             = runLeiden(g, opt);
        CHECK(r.runs >= 1);
        CHECK(r.runs <= 3);
    }

    SECTION("patience stops after that many runs without improvement") {
        Options opt               = test::makeOptions(5);
        opt.leidenParams.maxRuns  = 100;
        opt.leidenParams.patience = 2;
        const auto r              = runLeiden(g, opt);
        // The first run is accepted (Q > qTol) and later restarts find the same optimum,
        // so the loop ends after 1 + patience runs.
        CHECK(r.runs == 1 + opt.leidenParams.patience);
    }

    SECTION("timeLimit = 0 still makes exactly one run") {
        Options opt                = test::makeOptions(5);
        opt.leidenParams.timeLimit = 0;
        const auto r               = runLeiden(g, opt);
        CHECK(r.runs == 1);
        CHECK(r.communities.size() == 16);
    }

    SECTION("iterating each run until stable does not lower Q") {
        Options opt              = test::makeOptions(5);
        opt.leidenParams.maxRuns = 1;
        const Graph h            = test::undirectedGraph(300, plantedPartition(300, 6, 4, 0.5, 9));

        opt.leidenParams.nIterations = 1;
        const auto once              = runLeiden(h, opt);
        opt.leidenParams.nIterations = -1;
        const auto stable            = runLeiden(h, opt);

        CHECK(once.runs == 1);
        CHECK(stable.runs == 1);
        CHECK(stable.Q >= once.Q - 1e-12);
    }

    SECTION("louvainParams do not affect Leiden") {
        Options opt               = test::makeOptions(5);
        opt.leidenParams.maxRuns  = 1;
        opt.louvainParams.maxRuns = 50;
        CHECK(runLeiden(g, opt).runs == 1);
    }
}

TEST_CASE("runLeiden edge cases", "[leiden]") {
    SECTION("graph without vertices") {
        const auto r = runLeiden(Graph(0), Options{});
        CHECK(r.communities.empty());
    }

    SECTION("graph without edges: every vertex alone") {
        const auto r = runLeiden(Graph(4), Options{});
        CHECK(r.communities == std::vector<IndexType>{0, 1, 2, 3});
    }

    SECTION("isolated vertices stay singletons") {
        const Options opt = test::makeOptions(2);
        const Graph g     = twoCliques(6, 2); // vertices 12, 13 have no edges
        const auto r      = runLeiden(g, opt);
        REQUIRE(r.communities.size() == 14);
        CHECK(r.communities[12] != r.communities[13]);
        CHECK(test::nDistinct(r.communities) == 4);
    }

    SECTION("zero-weight edges are accepted and do not change the planted partition") {
        const Options opt = test::makeOptions(7);
        auto es           = twoCliqueEdges(5);
        es.emplace_back(1, 7, 0.0); // zero-weight edge across the cliques
        const Graph g = test::undirectedGraph(10, es);

        CommunitiesResult r;
        REQUIRE_NOTHROW(r = runLeiden(g, opt));
        REQUIRE(r.communities.size() == 10);
        CHECK(test::nDistinct(r.communities) == 2);
        CHECK(r.communities[0] != r.communities[5]);
    }
}

// ==================================================================== integration

TEST_CASE("phenograph with Leiden reproduces the reference communities", "[leiden]") {
    Options opt        = test::makeOptions(1);
    opt.clusteringAlgo = ClusteringAlgo::Leiden;
    opt.minClusterSize = 0; // keep every cluster

    const PhenographResult r = phenograph(test::fixedKnn(), opt);

    CHECK(test::samePartition(r.communities, test::communities));
    CHECK(r.Q == Approx(test::kQLouvain).margin(1e-6));
}

TEST_CASE("Leiden options", "[leiden][options]") {
    CHECK(toString(ClusteringAlgo::Leiden) == "leiden");
    CHECK(toString(LeidenQuality::Modularity) == "modularity");
    CHECK(toString(LeidenQuality::RB) == "rb");
    CHECK(toString(LeidenQuality::CPM) == "cpm");

    Options opt;
    CHECK(opt.leidenParams.quality == LeidenQuality::Modularity);
    CHECK(opt.leidenParams.resolution == 1.0);
    opt.clusteringAlgo = ClusteringAlgo::Leiden;
    CHECK_NOTHROW(validate(opt));

    opt.leidenParams.theta = 0.0; // greedy refinement
    CHECK_NOTHROW(validate(opt));

    CHECK(opt.leidenParams.nIterations == -1); // until stable
    opt.leidenParams.nIterations = 1;
    CHECK_NOTHROW(validate(opt));
    opt.leidenParams.nIterations = 2;
    CHECK_NOTHROW(validate(opt));

    auto invalid = [](auto mutate) {
        Options o;
        o.clusteringAlgo = ClusteringAlgo::Leiden;
        mutate(o.leidenParams);
        return o;
    };
    opt.leidenParams.quality    = LeidenQuality::CPM;
    opt.leidenParams.resolution = 0.0;
    CHECK_NOTHROW(validate(opt));
    opt.leidenParams.quality    = LeidenQuality::RB;
    opt.leidenParams.resolution = 2.5;
    CHECK_NOTHROW(validate(opt));

    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.quality = static_cast<LeidenQuality>(7); })),
                    std::invalid_argument);
    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.resolution = -0.1; })), std::invalid_argument);
    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.resolution = std::numeric_limits<double>::infinity(); })),
                    std::invalid_argument);
    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.resolution = std::numeric_limits<double>::quiet_NaN(); })),
                    std::invalid_argument);
    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.theta = -0.1; })), std::invalid_argument);
    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.theta = std::numeric_limits<double>::quiet_NaN(); })),
                    std::invalid_argument);
    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.nIterations = 0; })), std::invalid_argument);
    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.nIterations = -2; })), std::invalid_argument);
    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.qTol = -1; })), std::invalid_argument);
    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.timeLimit = 0; })), std::invalid_argument);
    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.maxRuns = 0; })), std::invalid_argument);
    CHECK_THROWS_AS(validate(invalid([](LeidenParams& p) { p.patience = 0; })), std::invalid_argument);
}
