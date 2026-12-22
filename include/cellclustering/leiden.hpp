/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef CELLCLUSTERING_LEIDEN_HPP
#define CELLCLUSTERING_LEIDEN_HPP

#include "cellclustering/options.hpp"
#include "cellclustering/types.hpp"

namespace cellclustering {

    // Repeated randomized Leiden (Traag, Waltman & van Eck 2019), keeping the best partition. Optimizes
    // opt.leidenParams.quality: modularity, or RB or CPM with opt.leidenParams.resolution; the result's Q is
    // that quality. Same restart policy as runLouvain, with opt.leidenParams: a restart is accepted if
    // it beats the best Q by more than q_tol; stop after `patience` runs without acceptance,
    // `max_runs` runs, or `time_limit` seconds. Every run iterates Leiden `nIterations` times (-1: until
    // the partition no longer changes), each iteration continuing from the previous one's result; only
    // a run's final partition takes part in the restart policy. `graph` must be undirected: every edge {i, j}
    // stored in both rows with the same weight (as symmetrize() returns; parallel entries add up,
    // a self-loop is stored once). Weights must be >= 0.
    CommunitiesResult runLeiden(const Graph& graph, const Options& opt);

} // namespace cellclustering

#endif // CELLCLUSTERING_LEIDEN_HPP
