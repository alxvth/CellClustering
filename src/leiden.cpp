/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "cellclustering/leiden.hpp"

// The adaptor must precede every Boost.Graph header (two-phase lookup).
#include "graph_boost_adaptor.hpp"

#include "leiden_clustering.hpp"

#include <algorithm>
#include <chrono>
#include <random>

namespace cellclustering {

    CommunitiesResult runLeiden(const Graph& graph, const Options& opt) {
        using clock         = std::chrono::steady_clock;
        const auto tic      = clock::now();
        const std::size_t n = graph.size();

        CommunitiesResult best;
        const auto& params = opt.leidenParams;

        // modularity is undefined, RB and CPM are 0; every vertex is alone
        if (std::ranges::all_of(graph, [](const EdgeList& row) { return row.empty(); })) {
            best.communities.resize(n);
            for (std::size_t i = 0; i < n; ++i)
                best.communities[i] = i;
            return best;
        }

        std::mt19937_64 master(opt.seed ? *opt.seed : std::random_device{}());
        const WeightMap weights{}; // reads the weight stored in each entry
        std::vector<IndexType> comm(n);

        double qRef  = 0.0; // best accepted Q (reference starts at 0)
        int run      = 0;
        int updated  = 0;
        auto elapsed = [&] { return std::chrono::duration<double>(clock::now() - tic).count(); };
        // The first run is unconditional so a result always exists.
        while (run == 0 || (run - updated < params.patience && run < params.maxRuns && elapsed() < params.timeLimit)) {
            std::mt19937_64 gen(master());
            auto cmap = boost::make_iterator_property_map(comm.begin(), boost::get(boost::vertex_index, graph));
            const auto cluster = [&](auto f) {
                return boost::leiden_clustering(graph, cmap, weights, gen, f, params.theta, params.nIterations);
            };
            double q = 0.0;
            switch (params.quality) {
            case LeidenQuality::Modularity:
                q = cluster(boost::newman_and_girvan{});
                break;
            case LeidenQuality::RB:
                q = cluster(boost::reichardt_bornholdt{params.resolution});
                break;
            case LeidenQuality::CPM:
                q = cluster(boost::constant_potts_model{params.resolution});
                break;
            }
            ++run;
            if (best.communities.empty()) { // always keep something, even if q <= q_tol
                best.communities.assign(comm.begin(), comm.end());
                best.Q = q;
            }
            if (q - qRef > params.qTol) {
                qRef    = q;
                updated = run;
                best.Q  = q;
                best.communities.assign(comm.begin(), comm.end());
            }
        }
        best.runs = run;
        return best;
    }

} // namespace cellclustering
