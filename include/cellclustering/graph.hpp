/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef CELLCLUSTERING_GRAPH_HPP
#define CELLCLUSTERING_GRAPH_HPP

#include "cellclustering/types.hpp"

namespace cellclustering {

    // Jaccard coefficient |N(i) INTERSECT N(j)| / |N(i) UNION N(j)| for every kNN edge i->j.
    // Returns a directed graph: row i holds the edges i->j in neighbour order.
    // Entries with zero overlap are dropped.
    Graph jaccardKernel(const KnnResult& knn, int nJobs = -1);

    // Gaussian kernel of the kNN distances: exp(-0.5 (d/sigma)^2) / (sigma sqrt(2 pi)).
    // Returns a directed graph: row i holds the edges i->j in neighbour order.
    // Only positive sigma are valid, this implementation chooses to return Graph(n) otherwise
    Graph gaussianKernel(const KnnResult& knn, double sigma = 1.0);

    // Symmetrize a directed graph. prune=false: (G + G^T) / 2. prune=true: G ∘ G^T.
    // Repeated entries for the same i->j are summed first. The result is undirected:
    // every edge {i, j} is stored in both rows with the same weight, rows are sorted by
    // neighbour index, and self-loops and zero weights are dropped.
    Graph symmetrize(const Graph& graph, bool prune);

} // namespace cellclustering

#endif // CELLCLUSTERING_GRAPH_HPP
