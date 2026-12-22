/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef CELLCLUSTERING_LOUVAIN_HPP
#define CELLCLUSTERING_LOUVAIN_HPP

#include "cellclustering/options.hpp"
#include "cellclustering/types.hpp"

namespace cellclustering {

    // Repeated randomized Louvain (Boost.Graph `louvain_clustering`), keeping the best
    // partition. Same restart policy as the reference `runlouvain`: a restart is accepted if
    // it beats the best Q by more than q_tol; stop after `patience` runs without
    // acceptance, `max_runs` runs, or `time_limit` seconds. `graph` must be undirected:
    // every edge {i, j} stored in both rows with the same weight (as symmetrize() returns;
    // parallel entries add up, a self-loop is stored once). Weights must be >= 0.
    CommunitiesResult runLouvain(const Graph& graph, const Options& opt);

} // namespace cellclustering

#endif // CELLCLUSTERING_LOUVAIN_HPP
