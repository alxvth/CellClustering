/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Reichardt-Bornholdt Potts model (RB) with the configuration null model, with the same interface as
// boost::newman_and_girvan in <boost/graph/louvain_quality_functions.hpp>:
//
//   H = sum_ij (A_ij - gamma k_i k_j / 2m) delta(c_i, c_j) = sum_c [ 2 e_c - gamma * K_c^2 / (2m) ]
//
// e_c is the total weight of the edges inside community c (a self-loop counts once), K_c the sum of the
// weighted degrees in c (a self-loop adds twice its weight), m the total edge weight and gamma the
// resolution. Larger gamma gives smaller communities.
//
//   J. Reichardt, S. Bornholdt (2006). Statistical mechanics of community detection.
//   Physical Review E 74, 016110.
//
// H sums over ordered vertex pairs, as on Wikipedia and in leidenalg's RBConfigurationVertexPartition,
// whose quality() it equals on undirected graphs. With gamma = 1, H = 2m * modularity.
//
// gain() is half the change of H (the change per unordered pair), the same units as newman_and_girvan's
// and constant_potts_model's gains, so theta in leiden_clustering means the same for all three. With
// gamma = 1 it is bit-identical to newman_and_girvan's, so both give the same partitions.
//
// IMPORTANT: include graph_boost_adaptor.hpp BEFORE this header (two-phase lookup).
#ifndef CELLCLUSTERING_REICHARDT_BORNHOLDT_HPP
#define CELLCLUSTERING_REICHARDT_BORNHOLDT_HPP

#include <boost/graph/graph_traits.hpp>
#include <boost/property_map/property_map.hpp>
#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>

#include <cstddef>

namespace boost {

    struct reichardt_bornholdt {
        /// Resolution gamma, >= 0. 1 gives the modularity optima.
        double resolution = 1.0;

        reichardt_bornholdt() = default;
        explicit reichardt_bornholdt(const double gamma) : resolution(gamma) {}

        /// @brief Traverse the graph to compute H, filling the incremental state.
        /// @param k out: vertex -> weighted degree
        /// @param in out: community -> twice the internal edge weight, 2 e_c
        /// @param tot out: community -> K_c
        /// @param m out: total edge weight
        template <class Graph, class CommunityMap, class WeightMap, class VertexDegreeMap, class CommunityInMap,
                  class CommunityTotMap>
        typename property_traits<WeightMap>::value_type
        quality(const Graph& g, const CommunityMap& communities, const WeightMap& weights, VertexDegreeMap k,
                CommunityInMap in, CommunityTotMap tot, typename property_traits<WeightMap>::value_type& m) const {
            using community_type = typename property_traits<CommunityMap>::value_type;
            using weight_type    = typename property_traits<WeightMap>::value_type;

            m = weight_type(0);
            boost::unordered_flat_set<community_type> communities_set;
            typename graph_traits<Graph>::vertex_iterator vi, vi_end;
            for (boost::tie(vi, vi_end) = vertices(g); vi != vi_end; ++vi) {
                put(k, *vi, weight_type(0));
                const community_type c = get(communities, *vi);
                if (communities_set.insert(c).second) {
                    put(in, c, weight_type(0));
                    put(tot, c, weight_type(0));
                }
            }

            // Same arithmetic as newman_and_girvan::quality, so that the state is bit-identical
            typename graph_traits<Graph>::edge_iterator ei, ei_end;
            for (boost::tie(ei, ei_end) = edges(g); ei != ei_end; ++ei) {
                const auto src             = source(*ei, g);
                const auto trg             = target(*ei, g);
                const weight_type w        = get(weights, *ei);
                const community_type c_src = get(communities, src);
                const community_type c_trg = get(communities, trg);
                if (src == trg) { // a self-loop adds 2w to its vertex's degree
                    put(k, src, get(k, src) + weight_type(2) * w);
                    put(tot, c_src, get(tot, c_src) + weight_type(2) * w);
                    put(in, c_src, get(in, c_src) + weight_type(2) * w);
                } else {
                    put(k, src, get(k, src) + w);
                    put(k, trg, get(k, trg) + w);
                    put(tot, c_src, get(tot, c_src) + w);
                    put(tot, c_trg, get(tot, c_trg) + w);
                    if (c_src == c_trg)
                        put(in, c_src, get(in, c_src) + weight_type(2) * w);
                }
                m += weight_type(2) * w;
            }
            m /= weight_type(2);

            if (m == weight_type(0))
                return weight_type(0);
            weight_type h(0);
            for (const community_type& c : communities_set)
                h += term(get(in, c), get(tot, c), m);
            return h;
        }

        /// @brief H of a partition.
        template <class Graph, class CommunityMap, class WeightMap>
        typename property_traits<WeightMap>::value_type quality(const Graph& g, const CommunityMap& communities,
                                                                const WeightMap& weights) const {
            using community_type    = typename property_traits<CommunityMap>::value_type;
            using weight_type       = typename property_traits<WeightMap>::value_type;
            using vertex_descriptor = typename graph_traits<Graph>::vertex_descriptor;

            boost::unordered_flat_map<vertex_descriptor, weight_type> k_storage;
            boost::unordered_flat_map<community_type, weight_type> in_storage, tot_storage;
            weight_type m;
            return quality(g, communities, weights, make_assoc_property_map(k_storage),
                           make_assoc_property_map(in_storage), make_assoc_property_map(tot_storage), m);
        }

        /// @brief H from the incremental state of communities 0..num_communities-1 (no graph traversal).
        template <typename CommunityInMap, typename CommunityTotMap, typename WeightType>
        WeightType quality(CommunityInMap in, CommunityTotMap tot, WeightType m,
                           const std::size_t num_communities) const {
            if (m == WeightType(0))
                return WeightType(0);
            WeightType h(0);
            for (std::size_t c = 0; c < num_communities; ++c)
                if (get(tot, c) > WeightType(0))
                    h += term(get(in, c), get(tot, c), m);
            return h;
        }

        /// @brief Remove a vertex of weighted degree k_v from old_comm.
        template <typename CommunityInMap, typename CommunityTotMap, typename CommunityType, typename WeightType>
        static void remove(CommunityInMap in, CommunityTotMap tot, CommunityType old_comm, WeightType k_v,
                           WeightType k_v_in_old, WeightType w_selfloop = WeightType(0)) {
            put(in, old_comm, get(in, old_comm) - (WeightType(2) * k_v_in_old + w_selfloop));
            put(tot, old_comm, get(tot, old_comm) - k_v);
        }

        /// @brief Insert a vertex of weighted degree k_v into new_comm.
        template <typename CommunityInMap, typename CommunityTotMap, typename CommunityType, typename WeightType>
        static void insert(CommunityInMap in, CommunityTotMap tot, CommunityType new_comm, WeightType k_v,
                           WeightType k_v_in_new, WeightType w_selfloop = WeightType(0)) {
            put(in, new_comm, get(in, new_comm) + (WeightType(2) * k_v_in_new + w_selfloop));
            put(tot, new_comm, get(tot, new_comm) + k_v);
        }

        /// @brief Half the change of H when a vertex of degree k_v, not in any community, joins target_comm:
        /// k_v_in_target - gamma k_v K_C / 2m. Computed as newman_and_girvan's gain scaled by gamma, so
        /// that gamma = 1 gives bit-identical gains.
        template <typename CommunityTotMap, typename CommunityType, typename WeightType>
        WeightType gain(CommunityTotMap tot, WeightType m, CommunityType target_comm, WeightType k_v_in_target,
                        WeightType k_v) const {
            if (m == WeightType(0))
                return WeightType(0);
            return k_v_in_target -
                   static_cast<WeightType>(resolution) * ((get(tot, target_comm) * k_v) / (WeightType(2) * m));
        }

    private:
        /// 2 e_c - gamma K_c^2 / 2m, from in = 2 e_c and tot = K_c
        template <typename WeightType>
        WeightType term(const WeightType in, const WeightType tot, const WeightType m) const {
            return in - static_cast<WeightType>(resolution) * tot * tot / (WeightType(2) * m);
        }
    };

} // namespace boost

#endif // CELLCLUSTERING_REICHARDT_BORNHOLDT_HPP
