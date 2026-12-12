#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <tuple>
#include <vector>

#include "cellclustering/graph.hpp"
#include "cellclustering/types.hpp"

#include "test_utils.hpp"

using namespace cellclustering;
using Catch::Approx;

namespace {

    using WEdge = std::tuple<IndexType, IndexType, DistanceType>; // (source, target, weight)

    KnnResult makeKnn(const std::size_t k, std::vector<EdgeList> rows) {
        KnnResult r;
        r.k            = k;
        r.neighborList = std::move(rows);
        return r;
    }

    // All entries of g as (row, neighbour, weight), sorted.
    std::vector<WEdge> allEdgesOf(const Graph& g) {
        auto out = test::entriesOf(g);
        std::ranges::sort(out);
        return out;
    }

    void requireEdges(const std::vector<WEdge>& actual, const std::vector<WEdge>& expected) {
        REQUIRE(actual.size() == expected.size());
        for (std::size_t i = 0; i < actual.size(); ++i) {
            INFO("edge index " << i);
            CHECK(std::get<0>(actual[i]) == std::get<0>(expected[i]));
            CHECK(std::get<1>(actual[i]) == std::get<1>(expected[i]));
            CHECK(std::get<2>(actual[i]) == Approx(std::get<2>(expected[i])).margin(1e-12));
        }
    }

    // k-NN of `cliques` disjoint cliques of `size` nodes each (k = size - 1).
    KnnResult cliqueKnn(const std::size_t cliques, const std::size_t size) {
        std::vector<EdgeList> rows(cliques * size);
        for (std::size_t c = 0; c < cliques; ++c)
            for (std::size_t i = 0; i < size; ++i)
                for (std::size_t j = 0; j < size; ++j)
                    if (i != j)
                        rows[c * size + i].emplace_back(c * size + j, 1.0);
        return makeKnn(size - 1, std::move(rows));
    }

    double gauss(const double d, const double sigma) {
        const double x = d / sigma;
        return std::exp(-0.5 * x * x) / (sigma * std::sqrt(2.0 * std::numbers::pi_v<double>));
    }

} // namespace

// ---------------------------------------------------------------------------------------------
// jaccardKernel
// ---------------------------------------------------------------------------------------------

TEST_CASE("jaccardKernel: empty input", "[graph][jaccard]") {
    SECTION("no rows") {
        const Graph g = jaccardKernel(makeKnn(3, {}));
        CHECK(g.size() == 0);
        CHECK(test::numEntries(g) == 0);
    }
    SECTION("k == 0 keeps the vertices but has no edges") {
        const Graph g = jaccardKernel(makeKnn(0, std::vector<EdgeList>(3)));
        CHECK(g.size() == 3);
        CHECK(test::numEntries(g) == 0);
    }
}

TEST_CASE("jaccardKernel: complete graph on 4 nodes (k = 3)", "[graph][jaccard]") {
    // N(i) = all other nodes. For edge i->j: |N(i) AND N(j)| = 2, so w = 2 / (2*3 - 2) = 0.5.
    const Graph g = jaccardKernel(cliqueKnn(1, 4));
    CHECK(g.size() == 4);
    REQUIRE(test::numEntries(g) == 12); // directed kNN edges stay separate (no merging)
    for (const auto& [a, b, w] : allEdgesOf(g)) {
        CHECK(a != b);
        CHECK(w == Approx(0.5));
    }
}

TEST_CASE("jaccardKernel: ring with k = 2 drops zero-overlap edges", "[graph][jaccard]") {
    // N(i) = {i+1, i+2} mod 5. Only i -> i+1 shares one neighbour (i+2); i -> i+2 shares none.
    const auto knn = makeKnn(2, {
                                    {{1, 0.1}, {2, 0.2}},
                                    {{2, 0.1}, {3, 0.2}},
                                    {{3, 0.1}, {4, 0.2}},
                                    {{4, 0.1}, {0, 0.2}},
                                    {{0, 0.1}, {1, 0.2}},
                                });
    const Graph g  = jaccardKernel(knn);
    CHECK(g.size() == 5);
    // 1 / (2*2 - 1) = 1/3
    requireEdges(allEdgesOf(g), {{0, 1, 1.0 / 3}, {1, 2, 1.0 / 3}, {2, 3, 1.0 / 3}, {3, 4, 1.0 / 3}, {4, 0, 1.0 / 3}});
}

TEST_CASE("jaccardKernel: no overlap gives an edgeless graph with all vertices", "[graph][jaccard]") {
    const auto knn = makeKnn(1, {{{1, 1.0}}, {{0, 1.0}}, {{3, 1.0}}, {{2, 1.0}}});
    const Graph g  = jaccardKernel(knn);
    CHECK(g.size() == 4);
    CHECK(test::numEntries(g) == 0);
}

TEST_CASE("jaccardKernel: edge direction is preserved (source = row, target = neighbour)", "[graph][jaccard]") {
    const Graph g    = jaccardKernel(cliqueKnn(1, 3)); // k = 2, shared = 1, w = 1/3
    const auto edges = allEdgesOf(g);
    REQUIRE(edges.size() == 6);
    // both directions of every pair exist as separate edges
    for (IndexType i = 0; i < 3; ++i)
        for (IndexType j = 0; j < 3; ++j)
            if (i != j) {
                const auto n = std::ranges::count_if(
                    edges, [&](const WEdge& e) { return std::get<0>(e) == i && std::get<1>(e) == j; });
                CHECK(n == 1);
            }
}

TEST_CASE("jaccardKernel: weights are independent of neighbour order and distances", "[graph][jaccard]") {
    const auto a = makeKnn(2, {{{1, 0.1}, {2, 0.2}}, {{0, 0.1}, {2, 0.2}}, {{0, 0.1}, {1, 0.2}}});
    const auto b = makeKnn(2, {{{2, 9.0}, {1, 9.5}}, {{2, 1.0}, {0, 2.0}}, {{1, 3.0}, {0, 4.0}}});
    requireEdges(allEdgesOf(jaccardKernel(a)), allEdgesOf(jaccardKernel(b)));
}

TEST_CASE("jaccardKernel: weights lie in (0, 1]", "[graph][jaccard]") {
    const Graph g = jaccardKernel(cliqueKnn(2, 6));
    REQUIRE(test::numEntries(g) > 0);
    for (const auto& [a, b, w] : allEdgesOf(g)) {
        CHECK(w > 0.0);
        CHECK(w <= 1.0);
    }
}

// ---------------------------------------------------------------------------------------------
// gaussianKernel
// ---------------------------------------------------------------------------------------------

TEST_CASE("gaussianKernel: invalid sigma returns graph without edges", "[graph][gaussian]") {
    const auto knn = makeKnn(1, {{{1, 1.0}}, {{0, 1.0}}});

    const Graph g1 = gaussianKernel(knn, 0.0);
    CHECK(g1.size() == knn.nRows());
    CHECK(test::numEntries(g1) == 0);

    const Graph g2 = gaussianKernel(knn, -1.0);
    CHECK(g2.size() == knn.nRows());
    CHECK(test::numEntries(g2) == 0);

    const Graph g3 = gaussianKernel(knn, std::numeric_limits<double>::quiet_NaN());
    CHECK(g3.size() == knn.nRows());
    CHECK(test::numEntries(g3) == 0);
}

TEST_CASE("gaussianKernel: empty input", "[graph][gaussian]") {
    const Graph g = gaussianKernel(makeKnn(2, {}), 1.0);
    CHECK(g.size() == 0);
    CHECK(test::numEntries(g) == 0);
}

TEST_CASE("gaussianKernel: one edge per kNN entry with the expected weight", "[graph][gaussian]") {
    const auto knn = makeKnn(2, {
                                    {{1, 0.0}, {2, 1.0}},
                                    {{0, 0.5}, {2, 2.0}},
                                    {{1, 1.0}, {0, 3.0}},
                                });

    for (const double sigma : {0.5, 1.0, 2.5}) {
        INFO("sigma = " << sigma);
        const Graph g = gaussianKernel(knn, sigma);
        CHECK(g.size() == 3);
        requireEdges(allEdgesOf(g), {{0, 1, gauss(0.0, sigma)},
                                     {0, 2, gauss(1.0, sigma)},
                                     {1, 0, gauss(0.5, sigma)},
                                     {1, 2, gauss(2.0, sigma)},
                                     {2, 0, gauss(3.0, sigma)},
                                     {2, 1, gauss(1.0, sigma)}});
    }
}

TEST_CASE("gaussianKernel: default sigma is 1", "[graph][gaussian]") {
    const auto knn = makeKnn(1, {{{1, 0.7}}, {{0, 0.7}}});
    requireEdges(allEdgesOf(gaussianKernel(knn)), allEdgesOf(gaussianKernel(knn, 1.0)));
}

TEST_CASE("gaussianKernel: zero distance gives the peak 1 / (sigma sqrt(2 pi))", "[graph][gaussian]") {
    const auto knn   = makeKnn(1, {{{1, 0.0}}, {{0, 0.0}}});
    const auto edges = allEdgesOf(gaussianKernel(knn, 2.0));
    REQUIRE(edges.size() == 2);
    for (const auto& e : edges)
        CHECK(std::get<2>(e) == Approx(1.0 / (2.0 * std::sqrt(2.0 * std::numbers::pi_v<double>))));
}

TEST_CASE("gaussianKernel: weight decreases with distance and stays positive", "[graph][gaussian]") {
    const auto knn   = makeKnn(3, {{{1, 0.1}, {2, 1.0}, {3, 5.0}},
                                   {{0, 1.0}, {2, 1.0}, {3, 1.0}},
                                   {{0, 1.0}, {1, 1.0}, {3, 1.0}},
                                   {{0, 1.0}, {1, 1.0}, {2, 1.0}}});
    const auto edges = allEdgesOf(gaussianKernel(knn, 1.0));
    std::map<IndexType, double> fromZero;
    for (const auto& [a, b, w] : edges) {
        CHECK(w > 0.0);
        if (a == 0)
            fromZero[b] = w;
    }
    REQUIRE(fromZero.size() == 3);
    CHECK(fromZero[1] > fromZero[2]);
    CHECK(fromZero[2] > fromZero[3]);
}

TEST_CASE("gaussianKernel: larger sigma flattens the weights", "[graph][gaussian]") {
    const auto knn      = makeKnn(1, {{{1, 3.0}}, {{0, 3.0}}});
    const double narrow = std::get<2>(allEdgesOf(gaussianKernel(knn, 0.5)).front());
    const double wide   = std::get<2>(allEdgesOf(gaussianKernel(knn, 5.0)).front());
    // at d = 3 the wide kernel is much larger even though its peak is lower
    CHECK(wide > narrow);
}

// ---------------------------------------------------------------------------------------------
// symmetrize
// ---------------------------------------------------------------------------------------------

TEST_CASE("symmetrize: empty graph", "[graph][symmetrize]") {
    for (const bool prune : {false, true}) {
        const Graph g = symmetrize(Graph(0), prune);
        CHECK(g.size() == 0);
        CHECK(test::numEntries(g) == 0);
    }
}

TEST_CASE("symmetrize: vertex count is preserved, including isolated vertices", "[graph][symmetrize]") {
    const Graph in = test::directedGraph(10, {{0, 1, 1.0}, {1, 0, 1.0}});
    CHECK(symmetrize(in, false).size() == 10);
    CHECK(symmetrize(in, true).size() == 10);
}

TEST_CASE("symmetrize (average): mutual edges are averaged", "[graph][symmetrize]") {
    const Graph in = test::directedGraph(3, {{0, 1, 2.0}, {1, 0, 4.0}});
    // one undirected edge {0, 1}, weight (2 + 4) / 2, stored in both rows
    requireEdges(allEdgesOf(symmetrize(in, false)), {{0, 1, 3.0}, {1, 0, 3.0}});
}

TEST_CASE("symmetrize (average): one-directional edges are halved", "[graph][symmetrize]") {
    const Graph in = test::directedGraph(3, {{0, 1, 2.0}, {2, 1, 6.0}});
    requireEdges(test::lowerEdgesOf(symmetrize(in, false)), {{1, 0, 1.0}, {2, 1, 3.0}});
}

TEST_CASE("symmetrize (prune): only mutual edges survive, with product weight", "[graph][symmetrize]") {
    const Graph in = test::directedGraph(4, {{0, 1, 2.0}, {1, 0, 4.0}, {2, 3, 5.0}});
    requireEdges(test::lowerEdgesOf(symmetrize(in, true)), {{1, 0, 8.0}});
}

TEST_CASE("symmetrize: self-loops are removed", "[graph][symmetrize]") {
    const Graph in = test::directedGraph(3, {{0, 0, 5.0}, {1, 1, 5.0}, {0, 2, 1.0}, {2, 0, 1.0}});
    for (const bool prune : {false, true}) {
        const auto edges = allEdgesOf(symmetrize(in, prune));
        REQUIRE(edges.size() == 2); // {0, 2} in both rows
        CHECK(std::get<0>(edges[0]) == 0);
        CHECK(std::get<1>(edges[0]) == 2);
        CHECK(std::get<0>(edges[1]) == 2);
        CHECK(std::get<1>(edges[1]) == 0);
    }
}

TEST_CASE("symmetrize: output stores every pair once in each of its rows", "[graph][symmetrize]") {
    const Graph in = test::directedGraph(
        5, {{0, 1, 1.0}, {1, 0, 1.0}, {1, 2, 1.0}, {3, 2, 1.0}, {2, 3, 1.0}, {4, 0, 1.0}, {0, 4, 1.0}, {4, 4, 1.0}});
    for (const bool prune : {false, true}) {
        INFO("prune = " << prune);
        const Graph sym = symmetrize(in, prune);
        CHECK(test::isSymmetric(sym));
        std::map<std::pair<IndexType, IndexType>, int> count;
        for (const auto& [a, b, w] : test::entriesOf(sym)) {
            CHECK(a != b);
            ++count[{a, b}];
        }
        for (const auto& kv : count)
            CHECK(kv.second == 1);
    }
}

TEST_CASE("symmetrize: rows are sorted by neighbour index", "[graph][symmetrize]") {
    const Graph in = test::directedGraph(
        6, {{5, 0, 1.0}, {2, 4, 1.0}, {0, 3, 1.0}, {3, 5, 1.0}, {1, 3, 1.0}, {4, 3, 1.0}, {3, 2, 1.0}, {0, 1, 1.0}});
    for (const bool prune : {false, true}) {
        INFO("prune = " << prune);
        for (const auto& row : symmetrize(in, prune))
            CHECK(std::ranges::is_sorted(row, {}, &EdgeEntry::first));
    }
}

TEST_CASE("symmetrize: repeated entries for the same pair are summed per side", "[graph][symmetrize]") {
    // two upper entries (2 + 3) and one lower entry (4)
    const Graph in = test::directedGraph(2, {{0, 1, 2.0}, {0, 1, 3.0}, {1, 0, 4.0}});
    requireEdges(test::lowerEdgesOf(symmetrize(in, false)), {{1, 0, 0.5 * (4.0 + 5.0)}});
    requireEdges(test::lowerEdgesOf(symmetrize(in, true)), {{1, 0, 4.0 * 5.0}});
}

TEST_CASE("symmetrize: zero-weight results are dropped", "[graph][symmetrize]") {
    const Graph in = test::directedGraph(2, {{0, 1, 0.0}, {1, 0, 0.0}});
    CHECK(test::numEntries(symmetrize(in, false)) == 0);
    CHECK(test::numEntries(symmetrize(in, true)) == 0);
}

TEST_CASE("symmetrize: does not modify its input", "[graph][symmetrize]") {
    const Graph in    = test::directedGraph(3, {{0, 1, 2.0}, {1, 0, 4.0}, {2, 1, 1.0}});
    const auto before = allEdgesOf(in);
    (void)symmetrize(in, false);
    (void)symmetrize(in, true);
    requireEdges(allEdgesOf(in), before);
}

TEST_CASE("symmetrize: result is symmetric in the input direction", "[graph][symmetrize]") {
    // G and G^T must give the same symmetrized graph.
    const std::vector<WEdge> fwd = {{0, 1, 1.0}, {1, 2, 2.0}, {2, 0, 3.0}, {1, 0, 0.5}};
    std::vector<WEdge> rev;
    for (const auto& [a, b, w] : fwd)
        rev.emplace_back(b, a, w);
    for (const bool prune : {false, true})
        requireEdges(allEdgesOf(symmetrize(test::directedGraph(3, fwd), prune)),
                     allEdgesOf(symmetrize(test::directedGraph(3, rev), prune)));
}

TEST_CASE("symmetrize: jaccard kernel on a symmetric kNN graph", "[graph][pipeline]") {
    const auto knn = cliqueKnn(2, 4); // nodes 0-3 and 4-7, k = 3

    const Graph jac = jaccardKernel(knn); // 24 directed edges, each 0.5
    REQUIRE(test::numEntries(jac) == 24);

    for (const bool prune : {false, true}) {
        INFO("prune = " << prune);
        const Graph sym = symmetrize(jac, prune);
        CHECK(test::isSymmetric(sym));
        // 6 undirected pairs per clique. Average: 0.5. Prune: 0.5 * 0.5 = 0.25.
        const auto edges = test::lowerEdgesOf(sym);
        REQUIRE(edges.size() == 12);
        const double expectedW = prune ? 0.25 : 0.5;
        for (const auto& [a, b, w] : edges) {
            CHECK((a / 4) == (b / 4)); // no cross-clique edges
            CHECK(w == Approx(expectedW));
        }
        // 2m = 12 * w * 2; in_total = 2m; two equal communities -> Q = 1 - 2 * (1/2)^2 = 0.5
        CHECK(test::computeModularity(sym, {0, 0, 0, 0, 1, 1, 1, 1}) == Approx(0.5));
        CHECK(test::computeModularity(sym, {0, 1, 0, 1, 0, 1, 0, 1}) < 0.0);
    }
}

TEST_CASE("symmetrize: gaussian kernel on a symmetric kNN graph", "[graph][pipeline]") {
    const auto knn  = cliqueKnn(2, 3); // all distances == 1, k = 2
    const Graph sym = symmetrize(gaussianKernel(knn, 1.0), false);
    CHECK(test::isSymmetric(sym));
    const auto edges = test::lowerEdgesOf(sym);
    REQUIRE(edges.size() == 6);
    for (const auto& [a, b, w] : edges)
        CHECK(w == Approx(gauss(1.0, 1.0)));
    CHECK(test::computeModularity(sym, {0, 0, 0, 1, 1, 1}) == Approx(0.5));
}
