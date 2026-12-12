/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "cellclustering/graph.hpp"

#include "cellclustering/options.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <ranges>
#include <thread>

namespace {
    using namespace cellclustering;

    template <typename S, typename T> bool isEqual(const S x, const T y) {
        constexpr double absEpsilon = 1e-12;
        constexpr double relEpsilon = 1e-5;

        const double dx = static_cast<double>(x);
        const double dy = static_cast<double>(y);

        return std::abs(dx - dy) <= std::max(absEpsilon, relEpsilon * std::max(std::abs(dx), std::abs(dy)));
    }
} // namespace

namespace cellclustering {

    Graph jaccardKernel(const KnnResult& knn, int nJobs) {
        const std::size_t n = knn.nRows();
        const double twoK   = 2.0 * static_cast<double>(knn.k);

        if (isEqual(n, 0) || isEqual(twoK, 0))
            return Graph(n);

        // Check all points have k neighbors
        assert(knn.neighborList.front().size() == knn.k);
        assert(std::ranges::all_of(knn.neighborList,
                                   [&](const auto& row) { return row.size() == knn.neighborList.front().size(); }));

        const unsigned int numThreads = getNumThreads(nJobs);

        // Sort neighbour sets
        std::vector<std::vector<IndexType>> neighborsSets(n);
#pragma omp parallel for num_threads(numThreads) schedule(dynamic, 1)
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
            const auto& neighbors = knn.neighborList[i];
            neighborsSets[i].reserve(knn.k);
            for (auto const& j : std::views::keys(neighbors)) {
                neighborsSets[i].push_back(j);
            }
            std::ranges::sort(neighborsSets[i]);
        }

        // Check all sets have k neighbors
        assert(neighborsSets.front().size() == knn.k);
        assert(std::ranges::all_of(neighborsSets,
                                   [&](const auto& row) { return row.size() == neighborsSets.front().size(); }));

        // Compute Jaccard similarity; each thread fills its own rows of the graph
        Graph graph(n);

#pragma omp parallel for num_threads(numThreads) schedule(dynamic, 1)
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
            const auto& a   = neighborsSets[i];
            const auto& row = knn.neighborList[i];
            EdgeList& out   = graph[i];
            out.reserve(row.size());

            for (const auto& entry : row) {
                const IndexType j = entry.first;
                const auto& b     = neighborsSets[j];

                // Compute |N(i) INTERSECT N(j)|
                std::size_t shared = 0;
                for (auto p = a.begin(), q = b.begin(); p != a.end() && q != b.end();) {
                    if (*p < *q)
                        ++p;
                    else if (*q < *p)
                        ++q;
                    else {
                        ++shared;
                        ++p;
                        ++q;
                    }
                }

                // |N(i) INTERSECT N(j)| / |N(i) UNION N(j)| = |N(i) INTERSECT N(j)| / (2k - |N(i) INTERSECT N(j)|)
                if (const DistanceType v = static_cast<double>(shared) / (twoK - static_cast<double>(shared)); v > 0)
                    out.emplace_back(j, v);
            }
        }

        return graph;
    }

    Graph gaussianKernel(const KnnResult& knn, double sigma) {
        const std::size_t n = knn.nRows();

        if (isEqual(n, 0) || !(sigma > 0))
            return Graph(n);

        const double norm = 1.0 / (sigma * std::sqrt(2.0 * std::numbers::pi_v<double>));

        // Check all points have k neighbors
        assert(knn.neighborList.front().size() == knn.k);
        assert(std::ranges::all_of(knn.neighborList,
                                   [&](const auto& row) { return row.size() == knn.neighborList.front().size(); }));

        Graph graph(n);
        for (std::size_t i = 0; i < n; ++i) {
            const auto& row = knn.neighborList[i];
            graph[i].reserve(row.size());
            for (const auto& [j, dist] : row) {
                const double x = dist / sigma;
                graph[i].emplace_back(j, norm * std::exp(-0.5 * x * x));
            }
        }

        return graph;
    }

    Graph symmetrize(const Graph& g, bool prune) {
        const std::size_t n = g.size();

        // Every off-diagonal entry, keyed by its unordered pair (hi > lo)
        struct Entry {
            IndexType hi, lo;
            bool lower; // true if stored as hi -> lo (lower triangle)
            DistanceType w;
        };

        std::size_t total = 0;
        for (const auto& row : g)
            total += row.size();

        std::vector<Entry> e;
        e.reserve(total);
        for (IndexType i = 0; i < n; ++i) {
            for (const auto& [j, w] : g[i]) {
                assert(j < n);
                if (i == j)
                    continue;
                e.push_back(i > j ? Entry{i, j, true, w} : Entry{j, i, false, w});
            }
        }
        std::ranges::sort(e, [](const Entry& a, const Entry& b) { return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo; });

        // Merge each pair: sum each direction, then combine. Reuses Entry with w = merged weight.
        std::vector<Entry> merged;
        std::vector<std::size_t> degree(n, 0);
        for (std::size_t p = 0; p < e.size();) {
            std::size_t q      = p;
            DistanceType lower = 0, upper = 0;
            for (; q < e.size() && e[q].hi == e[p].hi && e[q].lo == e[p].lo; ++q)
                (e[q].lower ? lower : upper) += e[q].w;
            const DistanceType val = prune ? lower * upper : 0.5 * (lower + upper);
            if (!isEqual(val, 0)) {
                merged.push_back({e[p].hi, e[p].lo, true, val});
                ++degree[e[p].hi];
                ++degree[e[p].lo];
            }
            p = q;
        }

        // Store each edge in both rows. Pairs come sorted by (hi, lo), so row r first gets its
        // lower neighbours (while hi == r) and then its higher ones (as lo, for increasing hi):
        // every row ends up sorted by neighbour index.
        Graph out(n);
        for (IndexType v = 0; v < n; ++v)
            out[v].reserve(degree[v]);
        for (const auto& m : merged) {
            out[m.hi].emplace_back(m.lo, m.w);
            out[m.lo].emplace_back(m.hi, m.w);
        }
        return out;
    }

} // namespace cellclustering
