/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Constant Potts Model (CPM) quality function, with the same interface as boost::newman_and_girvan
// in <boost/graph/louvain_quality_functions.hpp>:
//
//   H = sum_c [ e_c - gamma * binom(n_c, 2) ]
//
// e_c is the total weight of the edges inside community c (a self-loop counts once) and n_c the sum
// of the node sizes in c (its vertex count unless node sizes are given). gamma is the resolution: a
// community is worth keeping if its edge density exceeds gamma.
//
//   V.A. Traag, P. Van Dooren, Y. Nesterov (2011). Narrow scope for resolution-limit-free community
//   detection. Physical Review E 84, 016114.
//   V.A. Traag, L. Waltman, N.J. van Eck (2019). From Louvain to Leiden: guaranteeing
//   well-connected communities. Scientific Reports 9, 5233.
//
// leidenalg's CPMVertexPartition has the same optima but, on undirected graphs, reports 2H (it sums
// over ordered vertex pairs). Unlike modularity, H is not invariant to scaling the edge weights, so
// gamma has to match the weight scale.
//
// In the incremental interface the role of the vertex degree k_v is played by the node size n_v,
// and tot[c] holds n_c. Graph aggregation must therefore carry node sizes along; leiden_clustering
// does so for every quality function that declares `uses_node_sizes`.
//
// IMPORTANT: include graph_boost_adaptor.hpp BEFORE this header (two-phase lookup).
#ifndef CELLCLUSTERING_CONSTANT_POTTS_MODEL_HPP
#define CELLCLUSTERING_CONSTANT_POTTS_MODEL_HPP

#include <boost/graph/graph_traits.hpp>
#include <boost/property_map/property_map.hpp>
#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>

#include <cstddef>
#include <type_traits>

namespace boost {

    struct constant_potts_model {
        /// Tells leiden_clustering that the per-vertex weight k_v is a node size, to be summed on aggregation.
        using uses_node_sizes = std::true_type;

        /// Resolution gamma, >= 0. 1 is leidenalg's default; graphs with weights <= 1 need a smaller value.
        double resolution = 1.0;

        constant_potts_model() = default;
        explicit constant_potts_model(const double gamma) : resolution(gamma) {}

        /// @brief Traverse the graph to compute H, filling the incremental state.
        /// @param node_size ReadablePropertyMap vertex -> node size n_v
        /// @param k out: vertex -> n_v
        /// @param in out: community -> twice the internal edge weight, 2 e_c
        /// @param tot out: community -> n_c
        /// @param m out: total edge weight
        template <class Graph, class CommunityMap, class WeightMap, class NodeSizeMap, class VertexSizeMap,
                  class CommunityInMap, class CommunityTotMap>
        typename property_traits<WeightMap>::value_type
        quality(const Graph& g, const CommunityMap& communities, const WeightMap& weights, const NodeSizeMap& node_size,
                VertexSizeMap k, CommunityInMap in, CommunityTotMap tot,
                typename property_traits<WeightMap>::value_type& m) const {
            using community_type = typename property_traits<CommunityMap>::value_type;
            using weight_type    = typename property_traits<WeightMap>::value_type;

            m = weight_type(0);
            boost::unordered_flat_set<community_type> communities_set;
            typename graph_traits<Graph>::vertex_iterator vi, vi_end;
            for (boost::tie(vi, vi_end) = vertices(g); vi != vi_end; ++vi) {
                const community_type c = get(communities, *vi);
                if (communities_set.insert(c).second) {
                    put(in, c, weight_type(0));
                    put(tot, c, weight_type(0));
                }
            }
            for (boost::tie(vi, vi_end) = vertices(g); vi != vi_end; ++vi) {
                const weight_type n_v  = get(node_size, *vi);
                const community_type c = get(communities, *vi);
                put(k, *vi, n_v);
                put(tot, c, get(tot, c) + n_v);
            }

            typename graph_traits<Graph>::edge_iterator ei, ei_end;
            for (boost::tie(ei, ei_end) = edges(g); ei != ei_end; ++ei) {
                const weight_type w = get(weights, *ei);
                m += w;
                const community_type c = get(communities, source(*ei, g));
                if (c == get(communities, target(*ei, g)))
                    put(in, c, get(in, c) + weight_type(2) * w);
            }

            weight_type h(0);
            for (const community_type& c : communities_set)
                h += term(get(in, c), get(tot, c));
            return h;
        }

        /// @brief As above, with every node size 1 (n_c = number of vertices in c).
        template <class Graph, class CommunityMap, class WeightMap, class VertexSizeMap, class CommunityInMap,
                  class CommunityTotMap>
        typename property_traits<WeightMap>::value_type
        quality(const Graph& g, const CommunityMap& communities, const WeightMap& weights, VertexSizeMap k,
                CommunityInMap in, CommunityTotMap tot, typename property_traits<WeightMap>::value_type& m) const {
            using weight_type = typename property_traits<WeightMap>::value_type;
            return quality(g, communities, weights, static_property_map<weight_type>(weight_type(1)), k, in, tot, m);
        }

        /// @brief H of a partition, every node size 1.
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
        WeightType quality(CommunityInMap in, CommunityTotMap tot, WeightType /*m*/,
                           const std::size_t num_communities) const {
            WeightType h(0);
            for (std::size_t c = 0; c < num_communities; ++c)
                if (get(tot, c) > WeightType(0))
                    h += term(get(in, c), get(tot, c));
            return h;
        }

        /// @brief Remove a vertex of size n_v from old_comm.
        /// @param n_v node size; k_v_in_old edge weight from the vertex to the rest of old_comm
        template <typename CommunityInMap, typename CommunityTotMap, typename CommunityType, typename WeightType>
        static void remove(CommunityInMap in, CommunityTotMap tot, CommunityType old_comm, WeightType n_v,
                           WeightType k_v_in_old, WeightType w_selfloop = WeightType(0)) {
            put(in, old_comm, get(in, old_comm) - (WeightType(2) * k_v_in_old + w_selfloop));
            put(tot, old_comm, get(tot, old_comm) - n_v);
        }

        /// @brief Insert a vertex of size n_v into new_comm.
        template <typename CommunityInMap, typename CommunityTotMap, typename CommunityType, typename WeightType>
        static void insert(CommunityInMap in, CommunityTotMap tot, CommunityType new_comm, WeightType n_v,
                           WeightType k_v_in_new, WeightType w_selfloop = WeightType(0)) {
            put(in, new_comm, get(in, new_comm) + (WeightType(2) * k_v_in_new + w_selfloop));
            put(tot, new_comm, get(tot, new_comm) + n_v);
        }

        /// @brief Change of H when a vertex of size n_v, not in any community, joins target_comm:
        /// binom(n_C + n_v, 2) - binom(n_C, 2) - binom(n_v, 2) = n_v n_C, so the gain is k_v_in_target - gamma n_v n_C.
        /// @param m unused (CPM has no null model normalisation)
        template <typename CommunityTotMap, typename CommunityType, typename WeightType>
        WeightType gain(CommunityTotMap tot, WeightType /*m*/, CommunityType target_comm, WeightType k_v_in_target,
                        WeightType n_v) const {
            return k_v_in_target - static_cast<WeightType>(resolution) * get(tot, target_comm) * n_v;
        }

    private:
        /// e_c - gamma binom(n_c, 2), from in = 2 e_c and tot = n_c
        template <typename WeightType> WeightType term(const WeightType in, const WeightType tot) const {
            return in / WeightType(2) -
                   static_cast<WeightType>(resolution) * tot * (tot - WeightType(1)) / WeightType(2);
        }
    };

} // namespace boost

#endif // CELLCLUSTERING_CONSTANT_POTTS_MODEL_HPP
