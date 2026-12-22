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

    template <typename G>
    Clustering leiden(const G& g, const std::uint64_t seed, const double theta = 0.01, const int nIterations = -1) {
        Clustering c;
        c.communities.resize(boost::num_vertices(g));
        auto cmap = boost::make_iterator_property_map(c.communities.begin(), boost::get(boost::vertex_index, g));
        std::mt19937_64 gen(seed);
        c.Q = boost::leiden_clustering(g, cmap, weights(g), gen, boost::newman_and_girvan{}, theta, nIterations);
        return c;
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

    // Largest modularity increase from moving one vertex to a neighbouring community or to a new,
    // empty one (<= 0 if no single-vertex move improves the partition).
    double bestSingleVertexMove(const std::size_t n, const std::vector<WEdge>& es, const std::vector<IndexType>& c) {
        std::vector<std::vector<IndexType>> neighbours(n);
        for (const auto& [a, b, w] : es) {
            neighbours[a].push_back(b);
            neighbours[b].push_back(a);
        }
        const double q0          = modularityOf(n, es, c);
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
                best     = std::max(best, modularityOf(n, es, moved) - q0);
            }
            moved[v] = c[v];
        }
        return best;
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

    Options opt;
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
