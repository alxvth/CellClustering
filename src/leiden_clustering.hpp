/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Leiden community detection for Boost.Graph, written in the style of
// <boost/graph/louvain_clustering.hpp> and reusing its aggregation helpers and quality functions.
//
//   V.A. Traag, L. Waltman, N.J. van Eck (2019). From Louvain to Leiden: guaranteeing
//   well-connected communities. Scientific Reports 9, 5233.
//   Supplementary Information, ALGORITHM A.2.
//
// Like louvain_clustering, this works on any undirected VertexListGraph + IncidenceGraph +
// EdgeListGraph with a vertex_index map, e.g. boost::adjacency_list<vecS, vecS, undirectedS>
// or cellclustering::Graph through graph_boost_adaptor.hpp.
//
// Quality functions: boost::newman_and_girvan (modularity), boost::reichardt_bornholdt (RB) and
// boost::constant_potts_model (CPM), or any other with the incremental interface. In that interface every vertex has a weight k_v
// (its degree for modularity) and tot[c] sums it over community c. A quality function that declares
// `using uses_node_sizes = std::true_type` gets k_v = node size instead: 1 on the input graph, and
// on an aggregate graph the sum of the sizes of the vertices merged into each node.
//
// IMPORTANT: include graph_boost_adaptor.hpp BEFORE this header (two-phase lookup).
#ifndef CELLCLUSTERING_LEIDEN_CLUSTERING_HPP
#define CELLCLUSTERING_LEIDEN_CLUSTERING_HPP

#include "constant_potts_model.hpp"
#include "reichardt_bornholdt.hpp"

#include <boost/graph/graph_concepts.hpp>
#include <boost/graph/graph_traits.hpp>
#include <boost/graph/louvain_clustering.hpp>
#include <boost/graph/louvain_quality_functions.hpp>

#include <boost/assert.hpp>
#include <boost/concept/assert.hpp>
#include <boost/iterator/counting_iterator.hpp>
#include <boost/property_map/property_map.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <limits>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

namespace boost {
    namespace leiden_detail {

        constexpr std::size_t no_label = std::numeric_limits<std::size_t>::max();

        /// @brief True if QualityFunction::uses_node_sizes is std::true_type (e.g. constant_potts_model).
        template <typename QualityFunction, typename = void> struct uses_node_sizes : std::false_type {};
        template <typename QualityFunction>
        struct uses_node_sizes<QualityFunction, std::void_t<typename QualityFunction::uses_node_sizes>>
            : QualityFunction::uses_node_sizes {};

        /// @brief Traverse the graph to fill the incremental state k, in, tot and m.
        /// k_v is the node size from `node_size` (by vertex index) if the quality function uses node sizes,
        /// otherwise whatever the quality function computes (the weighted degree for newman_and_girvan).
        template <typename QualityFunction, typename Graph, typename CommunityMap, typename WeightMap, typename KMap,
                  typename InMap, typename TotMap>
        void init_state(QualityFunction& f, const Graph& g, const CommunityMap& communities, const WeightMap& w,
                        const std::vector<typename property_traits<WeightMap>::value_type>& node_size, KMap k,
                        InMap in, TotMap tot, typename property_traits<WeightMap>::value_type& m) {
            BOOST_ASSERT(node_size.size() == num_vertices(g));
            if constexpr (uses_node_sizes<QualityFunction>::value)
                f.quality(g, communities, w, make_iterator_property_map(node_size.cbegin(), get(vertex_index, g)), k,
                          in, tot, m);
            else
                f.quality(g, communities, w, k, in, tot, m);
        }

        /// @brief Quality change of merging an isolated part of total weight k_part into a community of
        /// total weight tot_target, the two being joined by edge weight k_part_in_target.
        /// Evaluated through the incremental quality function's gain() (newman_and_girvan:
        /// k_part_in_target - tot_target * k_part / 2m; constant_potts_model, where the weights are node
        /// sizes: k_part_in_target - gamma * tot_target * k_part).
        template <typename QualityFunction, typename WeightType>
        WeightType gain_of(QualityFunction& f, WeightType tot_target, WeightType m, WeightType k_part_in_target,
                           WeightType k_part) {
            WeightType tot_storage[1] = {tot_target};
            auto tot = make_iterator_property_map(tot_storage, typed_identity_property_map<std::size_t>());
            return f.gain(tot, m, std::size_t(0), k_part_in_target, k_part);
        }

        /// @brief Relabel communities to 0..C-1 in vertex order.
        /// @pre every label is < num_vertices(g)
        /// @return the number of communities C
        template <typename Graph, typename CommunityMap>
        std::size_t compact_labels(const Graph& g, CommunityMap& communities) {
            using vertex_iterator = typename graph_traits<Graph>::vertex_iterator;

            std::vector<std::size_t> new_label(num_vertices(g), no_label);
            std::size_t next_label = 0;
            vertex_iterator vi, vi_end;
            for (boost::tie(vi, vi_end) = vertices(g); vi != vi_end; ++vi) {
                const std::size_t c = get(communities, *vi);
                BOOST_ASSERT(c < new_label.size());
                if (new_label[c] == no_label)
                    new_label[c] = next_label++;
                put(communities, *vi, new_label[c]);
            }
            return next_label;
        }

        /// @brief MOVENODESFAST (Algorithm A.2, lines 13-25): queue-based local moving.
        /// Visits every vertex once in random order; a vertex that moves re-queues its neighbours
        /// outside its new community. Only strictly positive moves are made, and a vertex may also
        /// move to an empty community.
        /// @param communities ReadWritePropertyMap vertex -> community label, labels in [0, num_vertices(g))
        /// @param node_size node sizes by vertex index (see init_state)
        template <typename QualityFunction, typename Graph, typename CommunityMap, typename WeightMap, typename URBG>
        void move_nodes_fast(const Graph& g, CommunityMap& communities, const WeightMap& w,
                             const std::vector<typename property_traits<WeightMap>::value_type>& node_size, URBG& gen,
                             QualityFunction& f) {
            using weight_type       = typename property_traits<WeightMap>::value_type;
            using vertex_descriptor = typename graph_traits<Graph>::vertex_descriptor;
            using vertex_iterator   = typename graph_traits<Graph>::vertex_iterator;
            using out_edge_iterator = typename graph_traits<Graph>::out_edge_iterator;

            const std::size_t n = num_vertices(g);
            auto idx_map        = get(vertex_index, g);
            auto label_map      = typed_identity_property_map<std::size_t>();

            // k: vertex -> weighted degree or node size; in, tot: community label -> internal / total of k
            std::vector<weight_type> k_vec(n, weight_type(0));
            std::vector<weight_type> in_vec(n, weight_type(0));
            std::vector<weight_type> tot_vec(n, weight_type(0));
            auto k   = make_iterator_property_map(k_vec.begin(), idx_map);
            auto in  = make_iterator_property_map(in_vec.begin(), label_map);
            auto tot = make_iterator_property_map(tot_vec.begin(), label_map);
            weight_type m;
            init_state(f, g, communities, w, node_size, k, in, tot, m);
            if (m == weight_type(0))
                return; // no edge weight: no move can improve the quality

            // Community sizes, and the labels that are free to open an empty community
            std::vector<std::size_t> comm_size(n, 0);
            vertex_iterator vi, vi_end;
            for (boost::tie(vi, vi_end) = vertices(g); vi != vi_end; ++vi)
                ++comm_size[get(communities, *vi)];
            std::vector<std::size_t> empty_comms;
            for (std::size_t c = n; c-- > 0;)
                if (comm_size[c] == 0)
                    empty_comms.push_back(c);

            // Q <- Queue(V(G)) in random order
            std::vector<vertex_descriptor> vertex_order = louvain_detail::get_vertex_vector(g);
            std::shuffle(vertex_order.begin(), vertex_order.end(), gen);
            std::deque<vertex_descriptor> queue(vertex_order.begin(), vertex_order.end());
            std::vector<char> queued(n, 1);

            // Neighbour community buffers
            std::vector<weight_type> neigh_weight_vec(n, weight_type(0));
            std::vector<char> is_neigh(n, 0);
            std::vector<std::size_t> neigh_comm;

            while (!queue.empty()) {
                const vertex_descriptor v = queue.front();
                queue.pop_front();
                queued[get(idx_map, v)] = 0;

                const std::size_t c_old = get(communities, v);
                const weight_type k_v   = get(k, v);
                weight_type w_selfloop  = 0;

                // Edge weight from v to each neighbouring community
                neigh_comm.clear();
                out_edge_iterator ei, ei_end;
                for (boost::tie(ei, ei_end) = out_edges(v, g); ei != ei_end; ++ei) {
                    const vertex_descriptor u = target(*ei, g);
                    if (u == v) {
                        w_selfloop += get(w, *ei);
                        continue;
                    }
                    const std::size_t c_u = get(communities, u);
                    if (!is_neigh[c_u]) {
                        is_neigh[c_u] = 1;
                        neigh_comm.push_back(c_u);
                    }
                    neigh_weight_vec[c_u] += get(w, *ei);
                }

                // Remove v from its community
                const weight_type k_v_in_old = neigh_weight_vec[c_old];
                f.remove(in, tot, c_old, k_v, k_v_in_old, w_selfloop);
                if (--comm_size[c_old] == 0) { // avoid round-off drift in empty communities
                    put(in, c_old, weight_type(0));
                    put(tot, c_old, weight_type(0));
                }

                // C' <- argmax over P and the empty community; staying wins ties
                std::size_t c_best    = c_old;
                weight_type best_gain = f.gain(tot, m, c_old, k_v_in_old, k_v);
                for (std::size_t c : neigh_comm) {
                    if (c == c_old)
                        continue;
                    const weight_type gain = f.gain(tot, m, c, neigh_weight_vec[c], k_v);
                    if (gain > best_gain) {
                        best_gain = gain;
                        c_best    = c;
                    }
                }
                // Moving to an empty community gains exactly 0. A vertex that is already alone
                // cannot do better by moving there.
                if (best_gain < weight_type(0) && comm_size[c_old] > 0) {
                    BOOST_ASSERT(!empty_comms.empty());
                    c_best    = empty_comms.back();
                    best_gain = weight_type(0);
                }

                // Insert v into the best community
                f.insert(in, tot, c_best, k_v, neigh_weight_vec[c_best], w_selfloop);
                if (c_best != c_old) {
                    if (comm_size[c_best] == 0) {
                        BOOST_ASSERT(empty_comms.back() == c_best);
                        empty_comms.pop_back();
                    }
                    if (comm_size[c_old] == 0)
                        empty_comms.push_back(c_old);
                    put(communities, v, c_best);
                }
                ++comm_size[c_best];

                // Clear neighbour buffers
                for (std::size_t c : neigh_comm) {
                    neigh_weight_vec[c] = weight_type(0);
                    is_neigh[c]         = 0;
                }

                // Make sure the neighbours of v outside C' will be visited
                if (c_best != c_old) {
                    for (boost::tie(ei, ei_end) = out_edges(v, g); ei != ei_end; ++ei) {
                        const vertex_descriptor u = target(*ei, g);
                        const std::size_t u_idx   = get(idx_map, u);
                        if (!queued[u_idx] && get(communities, u) != c_best) {
                            queued[u_idx] = 1;
                            queue.push_back(u);
                        }
                    }
                }
            }
        }

        /// @brief REFINEPARTITION and MERGENODESSUBSET (Algorithm A.2, lines 26-43).
        /// Starts from the singleton partition and, inside every community S of `communities`, merges
        /// well-connected singleton vertices into well-connected refined communities, choosing among the
        /// non-decreasing moves at random with probability ~ exp(gain / theta).
        /// theta <= 0 picks the best move instead (greedy).
        /// @return refined partition indexed by vertex index, labels in [0, num_vertices(g)).
        ///         Every refined community is a subset of a community of `communities`.
        template <typename QualityFunction, typename Graph, typename CommunityMap, typename WeightMap, typename URBG>
        std::vector<std::size_t>
        refine_partition(const Graph& g, const CommunityMap& communities, const WeightMap& w,
                         const std::vector<typename property_traits<WeightMap>::value_type>& node_size, URBG& gen,
                         QualityFunction& f, typename property_traits<WeightMap>::value_type theta) {
            using weight_type       = typename property_traits<WeightMap>::value_type;
            using vertex_descriptor = typename graph_traits<Graph>::vertex_descriptor;
            using out_edge_iterator = typename graph_traits<Graph>::out_edge_iterator;

            const std::size_t n = num_vertices(g);
            auto idx_map        = get(vertex_index, g);
            auto label_map      = typed_identity_property_map<std::size_t>();

            // P_refined <- SingletonPartition(G); refined labels are vertex indices
            std::vector<std::size_t> refined(n);
            std::iota(refined.begin(), refined.end(), std::size_t(0));

            // k: vertex -> ||v|| (weighted degree or node size); subset_tot: community S -> ||S||
            std::vector<weight_type> k_vec(n, weight_type(0));
            std::vector<weight_type> in_vec(n, weight_type(0));
            std::vector<weight_type> subset_tot(n, weight_type(0));
            auto k = make_iterator_property_map(k_vec.begin(), idx_map);
            weight_type m;
            init_state(f, g, communities, w, node_size, k, make_iterator_property_map(in_vec.begin(), label_map),
                       make_iterator_property_map(subset_tot.begin(), label_map), m);
            if (m == weight_type(0))
                return refined;

            // E(v, S - v): edge weight from v to the rest of its community S
            std::vector<weight_type> k_v_in_subset(n, weight_type(0));
            auto vertex_order = louvain_detail::get_vertex_vector(g);
            for (vertex_descriptor v : vertex_order) {
                const std::size_t s = get(communities, v);
                out_edge_iterator ei, ei_end;
                for (boost::tie(ei, ei_end) = out_edges(v, g); ei != ei_end; ++ei) {
                    const vertex_descriptor u = target(*ei, g);
                    if (u != v && get(communities, u) == s)
                        k_v_in_subset[get(idx_map, v)] += get(w, *ei);
                }
            }

            // Refined community state, indexed by refined label:
            //   tot  = ||C||, ext = E(C, S - C), size = |C|
            std::vector<weight_type> refined_tot(k_vec);
            std::vector<weight_type> refined_ext(k_v_in_subset);
            std::vector<std::size_t> refined_size(n, 1);
            auto refined_tot_map = make_iterator_property_map(refined_tot.begin(), label_map);

            // Neighbour community buffers
            std::vector<weight_type> neigh_weight_vec(n, weight_type(0));
            std::vector<char> is_neigh(n, 0);
            std::vector<std::size_t> neigh_comm;
            std::vector<std::size_t> candidates;
            std::vector<weight_type> candidate_gain;
            std::vector<double> cumulative;
            std::uniform_real_distribution<double> uniform(0.0, 1.0);

            // Communities are refined independently of each other, so one shuffled pass over all
            // vertices visits the vertices of every subset S in random order.
            std::shuffle(vertex_order.begin(), vertex_order.end(), gen);
            for (vertex_descriptor v : vertex_order) {
                const std::size_t v_idx    = get(idx_map, v);
                const std::size_t s        = get(communities, v);
                const std::size_t c_v      = refined[v_idx];
                const weight_type k_v      = k_vec[v_idx];
                const weight_type subset_k = subset_tot[s];

                // Only vertices still in a singleton community
                if (refined_size[c_v] != 1)
                    continue;
                // v in R: E(v, S - v) >= gamma ||v|| (||S|| - ||v||), i.e. v gains from joining S - v
                if (gain_of(f, subset_k - k_v, m, k_v_in_subset[v_idx], k_v) < weight_type(0))
                    continue;

                // Take v out of its singleton community
                refined_tot[c_v]  = weight_type(0);
                refined_ext[c_v]  = weight_type(0);
                refined_size[c_v] = 0;

                // Edge weight from v to each refined community inside S
                neigh_comm.clear();
                out_edge_iterator ei, ei_end;
                for (boost::tie(ei, ei_end) = out_edges(v, g); ei != ei_end; ++ei) {
                    const vertex_descriptor u = target(*ei, g);
                    if (u == v || get(communities, u) != s)
                        continue;
                    const std::size_t c_u = refined[get(idx_map, u)];
                    if (!is_neigh[c_u]) {
                        is_neigh[c_u] = 1;
                        neigh_comm.push_back(c_u);
                    }
                    neigh_weight_vec[c_u] += get(w, *ei);
                }

                // T: well-connected refined communities, E(C, S - C) >= gamma ||C|| (||S|| - ||C||).
                // Candidates are the members of T with a non-negative gain; staying alone gains 0.
                candidates.assign(1, c_v);
                candidate_gain.assign(1, weight_type(0));
                for (std::size_t c : neigh_comm) {
                    const weight_type c_k = refined_tot[c];
                    if (gain_of(f, subset_k - c_k, m, refined_ext[c], c_k) < weight_type(0))
                        continue;
                    const weight_type gain = f.gain(refined_tot_map, m, c, neigh_weight_vec[c], k_v);
                    if (gain >= weight_type(0)) {
                        candidates.push_back(c);
                        candidate_gain.push_back(gain);
                    }
                }

                // Pr(C' = C) ~ exp(gain(C) / theta); shifted by the maximum gain to avoid overflow
                const auto best    = std::max_element(candidate_gain.begin(), candidate_gain.end());
                std::size_t chosen = static_cast<std::size_t>(best - candidate_gain.begin());
                if (theta > weight_type(0) && candidates.size() > 1) {
                    cumulative.resize(candidates.size());
                    double total = 0.0;
                    for (std::size_t i = 0; i < candidates.size(); ++i) {
                        total += std::exp(static_cast<double>(candidate_gain[i] - *best) / static_cast<double>(theta));
                        cumulative[i] = total;
                    }
                    const double r = uniform(gen) * total;
                    chosen = static_cast<std::size_t>(std::upper_bound(cumulative.begin(), cumulative.end(), r) -
                                                      cumulative.begin());
                    chosen = std::min(chosen, candidates.size() - 1); // guard against round-off
                }
                const std::size_t c_new = candidates[chosen];

                // v -> C'. E(C + v, S - C - v) = E(C, S - C) + E(v, S - v) - 2 E(v, C)
                refined[v_idx] = c_new;
                refined_tot[c_new] += k_v;
                refined_ext[c_new] += k_v_in_subset[v_idx] - weight_type(2) * neigh_weight_vec[c_new];
                ++refined_size[c_new];

                for (std::size_t c : neigh_comm) {
                    neigh_weight_vec[c] = weight_type(0);
                    is_neigh[c]         = 0;
                }
            }

            return refined;
        }

        /// @brief True if the refinement merged no vertices (refine_partition labels each vertex by its index).
        inline bool is_singleton_partition(const std::vector<std::size_t>& refined) {
            return std::equal(refined.begin(), refined.end(), boost::counting_iterator<std::size_t>(0));
        }

        /// @brief Aggregate G based on P_refined and keep P on the aggregate graph (Algorithm A.2, lines 7-8).
        /// @param refined refined partition by vertex index, as returned by refine_partition
        /// @param node_size in: node sizes of g by vertex index; out: node sizes of the aggregate graph, each
        ///        the sum over the vertices merged into it
        /// @return louvain_detail::aggregation_result whose `partition` holds P, labels 0..|P|-1
        template <typename Graph, typename CommunityMap, typename WeightMap>
        auto aggregate_refined(const Graph& g, const CommunityMap& communities, const std::vector<std::size_t>& refined,
                               const WeightMap& w,
                               std::vector<typename property_traits<WeightMap>::value_type>& node_size) {
            using weight_type     = typename property_traits<WeightMap>::value_type;
            using vertex_iterator = typename graph_traits<Graph>::vertex_iterator;

            const std::size_t n = num_vertices(g);
            auto idx_map        = get(vertex_index, g);

            // P by vertex index
            std::vector<std::size_t> partition(n);
            vertex_iterator vi, vi_end;
            for (boost::tie(vi, vi_end) = vertices(g); vi != vi_end; ++vi)
                partition[get(idx_map, *vi)] = get(communities, *vi);

            // G <- AggregateGraph(G, P_refined)
            auto coarse =
                louvain_detail::aggregate(g, make_iterator_property_map(refined.begin(), idx_map), w, idx_map);

            // P <- {{v | v subset of C, v in V(G)} | C in P}
            const std::size_t n_coarse = num_vertices(coarse.graph);
            std::vector<weight_type> coarse_size(n_coarse, weight_type(0));
            for (std::size_t v = 0; v < n_coarse; ++v) {
                BOOST_ASSERT(!coarse.vertex_mapping[v].empty());
                put(coarse.partition, v, partition[coarse.vertex_mapping[v].front()]);
                for (std::size_t u : coarse.vertex_mapping[v])
                    coarse_size[v] += node_size[u];
            }
            node_size.swap(coarse_size);
            compact_labels(coarse.graph, coarse.partition);
            return coarse;
        }

        /// @brief Relabel to 0..C-1 in order of first occurrence.
        /// @pre every label is < labels.size()
        inline void canonicalize_labels(std::vector<std::size_t>& labels) {
            std::vector<std::size_t> new_label(labels.size(), no_label);
            std::size_t next_label = 0;
            for (std::size_t& l : labels) {
                BOOST_ASSERT(l < new_label.size());
                if (new_label[l] == no_label)
                    new_label[l] = next_label++;
                l = new_label[l];
            }
        }

        /// @brief One iteration of the Leiden algorithm (the body of the loop in Algorithm A.2), starting
        /// from the partition in `membership`.
        /// Each level: P <- MoveNodesFast(G, P); done <- |P| = |V(G)|; if not done, refine P and aggregate G
        /// based on P_refined. If the refinement merges nothing, the aggregate graph would equal G, so we stop
        /// there and return P. Each level thus shrinks G, which guarantees termination.
        /// @param membership in: start partition by vertex index, labels < num_vertices(g0);
        ///        out: the new partition by vertex index, labels 0..C-1 (not in vertex order)
        template <typename QualityFunction, typename Graph, typename WeightMap, typename URBG>
        void leiden_pass(const Graph& g0, std::vector<std::size_t>& membership, const WeightMap& w0, URBG& gen,
                         QualityFunction& f, typename property_traits<WeightMap>::value_type theta) {
            using weight_type = typename property_traits<WeightMap>::value_type;

            const std::size_t n = num_vertices(g0);
            BOOST_ASSERT(membership.size() == n);
            auto partition0 = make_iterator_property_map(membership.begin(), get(vertex_index, g0));

            // Every input vertex has size 1; aggregation sums the sizes of the merged vertices
            std::vector<weight_type> node_size(n, weight_type(1));

            move_nodes_fast(g0, partition0, w0, node_size, gen, f);
            if (compact_labels(g0, partition0) == n)
                return; // done: every community is a single vertex
            std::vector<std::size_t> refined = refine_partition(g0, partition0, w0, node_size, gen, f, theta);
            if (is_singleton_partition(refined))
                return;

            using level_t = std::vector<std::vector<std::size_t>>;
            std::vector<level_t> levels;

            auto coarse = aggregate_refined(g0, partition0, refined, w0, node_size);
            while (true) {
                levels.push_back(std::move(coarse.vertex_mapping));

                const auto coarse_w = get(edge_weight, coarse.graph);
                move_nodes_fast(coarse.graph, coarse.partition, coarse_w, node_size, gen, f);
                if (compact_labels(coarse.graph, coarse.partition) == num_vertices(coarse.graph))
                    break;

                refined = refine_partition(coarse.graph, coarse.partition, coarse_w, node_size, gen, f, theta);
                if (is_singleton_partition(refined))
                    break;

                coarse = aggregate_refined(coarse.graph, coarse.partition, refined, coarse_w, node_size);
            }

            // flat*(P)
            const std::size_t n_coarse = num_vertices(coarse.graph);
            std::vector<std::size_t> coarse_communities(n_coarse);
            for (std::size_t v = 0; v < n_coarse; ++v)
                coarse_communities[v] = get(coarse.partition, v);
            membership = louvain_detail::unfold(coarse_communities, levels, n);
        }

    } // namespace leiden_detail

    /// @brief Find a partition of the vertices of a graph that optimizes a quality function like modularity
    /// (newman_and_girvan), the Reichardt-Bornholdt Potts model (reichardt_bornholdt) or the Constant Potts
    /// Model (constant_potts_model), with the Leiden algorithm
    /// (Traag, Waltman & van Eck 2019, Algorithm A.2), starting from the singleton partition. Unlike Louvain,
    /// communities are refined into well-connected subsets before every aggregation, which keeps them connected.
    /// Every iteration after the first starts from the partition the previous one returned, so the
    /// quality never decreases from one iteration to the next. Once an iteration leaves the partition
    /// unchanged, no single vertex can improve the quality by moving to another community.
    /// @param components ReadWritePropertyMap vertex -> community label; receives labels 0..C-1
    /// @param theta randomness of the refinement phase, in units of the quality function's gain()
    ///        (edge weight for all three quality functions above). theta <= 0 makes the refinement greedy.
    /// @param n_iterations number of iterations. Negative: iterate until the partition no longer changes.
    ///        0 is treated as 1.
    /// @return the quality of the partition, f.quality(g0, components, w0) (modularity for newman_and_girvan).
    template <typename QualityFunction = newman_and_girvan, typename Graph, typename ComponentMap, typename WeightMap,
              typename URBG>
    typename property_traits<WeightMap>::value_type leiden_clustering(
        const Graph& g0, ComponentMap components, const WeightMap& w0, URBG&& gen,
        QualityFunction f                                     = QualityFunction{},
        typename property_traits<WeightMap>::value_type theta = typename property_traits<WeightMap>::value_type(0.01),
        int n_iterations                                      = -1) {
        // Graph concept checks
        BOOST_CONCEPT_ASSERT((VertexListGraphConcept<Graph>));
        BOOST_CONCEPT_ASSERT((IncidenceGraphConcept<Graph>));
        BOOST_CONCEPT_ASSERT((GraphPartitionQualityFunctionConcept<QualityFunction, Graph, ComponentMap, WeightMap>));
        BOOST_CONCEPT_ASSERT(
            (ReadWritePropertyMapConcept<ComponentMap, typename graph_traits<Graph>::vertex_descriptor>));
        BOOST_CONCEPT_ASSERT((ReadablePropertyMapConcept<WeightMap, typename graph_traits<Graph>::edge_descriptor>));

        static_assert(std::is_convertible<typename graph_traits<Graph>::directed_category, undirected_tag>::value,
                      "leiden_clustering requires an undirected graph");
        static_assert(
            louvain_detail::is_incremental_quality_function<QualityFunction, Graph, ComponentMap, WeightMap>::value,
            "leiden_clustering requires a quality function with incremental updates (gain/insert/remove)");

        using weight_type     = typename property_traits<WeightMap>::value_type;
        using vertex_iterator = typename graph_traits<Graph>::vertex_iterator;

        auto idx            = get(vertex_index, g0);
        const std::size_t n = num_vertices(g0);
        if (n == 0)
            return weight_type(0);

        // Initial singleton partition, by vertex index
        std::vector<std::size_t> vertex_index_to_community(n);
        std::iota(vertex_index_to_community.begin(), vertex_index_to_community.end(), std::size_t(0));

        // Every move strictly increases the quality and refinement and aggregation leave it unchanged, so
        // an iteration either changes the partition and raises the quality, or changes nothing. The quality
        // check below only guards against round-off making that untrue, which could otherwise loop forever.
        const bool until_stable  = n_iterations < 0;
        const int max_iterations = std::max(n_iterations, 1);
        std::vector<std::size_t> previous;
        weight_type q_previous = std::numeric_limits<weight_type>::lowest();
        for (int iteration = 0; until_stable || iteration < max_iterations; ++iteration) {
            previous = vertex_index_to_community;
            leiden_detail::leiden_pass(g0, vertex_index_to_community, w0, gen, f, theta);
            leiden_detail::canonicalize_labels(vertex_index_to_community);
            if (vertex_index_to_community == previous)
                break; // stable

            // No need to check after the last iteration
            if (!until_stable && iteration + 1 == max_iterations)
                break;
            const weight_type q =
                f.quality(g0, make_iterator_property_map(vertex_index_to_community.cbegin(), idx), w0);
            if (!(q > q_previous)) {
                vertex_index_to_community.swap(previous);
                break;
            }
            q_previous = q;
        }

        // Remap labels to 0, 1, ... in vertex order
        std::vector<std::size_t> label(n, leiden_detail::no_label);
        std::size_t next_label = 0;
        vertex_iterator vi, vi_end;
        for (boost::tie(vi, vi_end) = vertices(g0); vi != vi_end; ++vi) {
            std::size_t& l = label[vertex_index_to_community[get(idx, *vi)]];
            if (l == leiden_detail::no_label)
                l = next_label++;
            put(components, *vi, l);
        }

        return f.quality(g0, components, w0);
    }

} // namespace boost

#endif // CELLCLUSTERING_LEIDEN_CLUSTERING_HPP
