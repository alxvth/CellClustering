/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef CELLCLUSTERING_BASIC_TYPES_HPP
#define CELLCLUSTERING_BASIC_TYPES_HPP

// Scalar and edge-list aliases only. This header must not include any Boost.Graph
// header: graph_boost_adaptor.hpp relies on it to declare its boost:: overloads
// before <boost/graph/graph_concepts.hpp> is seen (two-phase lookup).

#include <cstddef>
#include <utility>
#include <vector>

namespace cellclustering {

    using IndexType     = std::size_t;
    using DataType      = float;
    using DistanceType  = double;
    using EdgeEntry     = std::pair<IndexType, DistanceType>;
    using EdgeList      = std::vector<EdgeEntry>;
    using IndexPair     = std::pair<IndexType, IndexType>;
    using IndexPairList = std::vector<IndexPair>;

    // Weighted graph as one adjacency row per vertex: graph[i] holds {j, w} entries.
    // Directed graphs store each entry i -> j once, in row i. Undirected graphs store
    // every edge {i, j} in both rows (see graph_boost_adaptor.hpp).
    using Graph = std::vector<EdgeList>;

} // namespace cellclustering

#endif // CELLCLUSTERING_BASIC_TYPES_HPP
