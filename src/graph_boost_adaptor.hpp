/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Makes `std::vector<std::vector<std::pair<std::size_t, double>>>`
// usable as a Boost.Graph graph for algorithms that need
// VertexListGraph + IncidenceGraph + EdgeListGraph + vertex_index).
//
// Storage contract (undirected, symmetric adjacency):
//   adj[u] contains {v, w}  <=>  adj[v] contains {u, w}
//   A self-loop (u,u,w) is stored ONCE in adj[u].
//
// IMPORTANT: include this header BEFORE <boost/graph/louvain_clustering.hpp>.
// It must also come before ANY header that includes <boost/graph/graph_concepts.hpp>
// (e.g. adjacency_list.hpp, hence cellclustering/types.hpp): the concept checks
// only find the boost:: overloads below if they are declared first.
#ifndef CELLCLUSTERING_GRAPH_BOOST_ADAPTOR_HPP
#define CELLCLUSTERING_GRAPH_BOOST_ADAPTOR_HPP

#include "cellclustering/basic_types.hpp" // must not pull in Boost.Graph concept headers

#include <boost/graph/graph_traits.hpp>
#include <boost/graph/properties.hpp>
#include <boost/iterator/counting_iterator.hpp>
#include <boost/iterator/iterator_facade.hpp>
#include <boost/property_map/property_map.hpp>

#include <cstddef>
#include <utility>
#include <vector>

namespace cellclustering {

    // ---------------------------------------------------------------- edge descriptor
    // Source vertex + pointer to the stored {target, weight} entry. Cheap to copy,
    // default-constructible, equality-comparable (as BGL concepts require).
    struct Edge {
        IndexType src          = 0;
        const EdgeEntry* entry = nullptr;
        friend bool operator==(const Edge& a, const Edge& b) {
            return a.entry == b.entry && a.src == b.src;
        }
        friend bool operator!=(const Edge& a, const Edge& b) {
            return !(a == b);
        }
    };

    // ---------------------------------------------------------------- out-edge iterator
    class OutEdgeIter : public boost::iterator_facade<OutEdgeIter, Edge, std::forward_iterator_tag, Edge> {
    public:
        OutEdgeIter() = default;
        OutEdgeIter(IndexType u, EdgeList::const_iterator it) : u_(u), it_(it) {}

    private:
        friend class boost::iterator_core_access;
        Edge dereference() const {
            return Edge{u_, &*it_};
        }
        bool equal(const OutEdgeIter& o) const {
            return it_ == o.it_;
        }
        void increment() {
            ++it_;
        }
        IndexType u_ = 0;
        EdgeList::const_iterator it_{};
    };

    // ---------------------------------------------------------------- edge iterator
    // Visits every undirected edge exactly once (only entries with u <= target).
    // Louvain relies on this: edges() feeds the degree/m computation, out_edges()
    // the gains; reporting both directions would double-count and break the gains.
    class EdgeIter : public boost::iterator_facade<EdgeIter, Edge, std::forward_iterator_tag, Edge> {
    public:
        EdgeIter() = default;
        EdgeIter(const Graph* g, IndexType u) : g_(g), u_(u) {
            if (u_ < g_->size())
                it_ = (*g_)[u_].begin();
            settle();
        }

    private:
        friend class boost::iterator_core_access;
        Edge dereference() const {
            return Edge{u_, &*it_};
        }
        bool equal(const EdgeIter& o) const {
            if (u_ != o.u_)
                return false;
            return u_ >= g_->size() || it_ == o.it_;
        }
        void increment() {
            ++it_;
            settle();
        }
        void settle() { // move to next valid entry with u <= target
            while (u_ < g_->size()) {
                const EdgeList& row = (*g_)[u_];
                while (it_ != row.end() && it_->first < u_)
                    ++it_;
                if (it_ != row.end())
                    return;
                if (++u_ < g_->size())
                    it_ = (*g_)[u_].begin();
            }
        }
        const Graph* g_ = nullptr;
        IndexType u_    = 0;
        EdgeList::const_iterator it_{};
    };

    struct traversal_tag : boost::vertex_list_graph_tag, boost::incidence_graph_tag, boost::edge_list_graph_tag {};

    // ---------------------------------------------------------------- weight map
    // Readable property map: edge descriptor -> weight stored in the EdgeEntry.
    struct WeightMap {
        using key_type   = Edge;
        using value_type = DistanceType;
        using reference  = DistanceType;
        using category   = boost::readable_property_map_tag;
    };
    inline DistanceType get(const WeightMap&, const Edge& e) {
        return e.entry->second;
    }

} // namespace cellclustering

namespace boost {

    // ---------------------------------------------------------------- graph_traits
    template <> struct graph_traits<cellclustering::Graph> {
        using vertex_descriptor      = cellclustering::IndexType;
        using edge_descriptor        = cellclustering::Edge;
        using directed_category      = undirected_tag;
        using edge_parallel_category = allow_parallel_edge_tag;
        using traversal_category     = cellclustering::traversal_tag;

        using vertex_iterator   = counting_iterator<cellclustering::IndexType>;
        using out_edge_iterator = cellclustering::OutEdgeIter;
        using edge_iterator     = cellclustering::EdgeIter;

        using vertices_size_type = std::size_t;
        using edges_size_type    = std::size_t;
        using degree_size_type   = std::size_t;

        static vertex_descriptor null_vertex() {
            return static_cast<vertex_descriptor>(-1);
        }
    };

    // ---------------------------------------------------------------- VertexListGraph
    inline std::pair<counting_iterator<cellclustering::IndexType>, counting_iterator<cellclustering::IndexType>>
    vertices(const cellclustering::Graph& g) {
        return {counting_iterator<cellclustering::IndexType>(0),
                counting_iterator<cellclustering::IndexType>(g.size())};
    }
    inline std::size_t num_vertices(const cellclustering::Graph& g) {
        return g.size();
    }

    // ---------------------------------------------------------------- IncidenceGraph
    inline std::pair<cellclustering::OutEdgeIter, cellclustering::OutEdgeIter>
    out_edges(cellclustering::IndexType u, const cellclustering::Graph& g) {
        return {cellclustering::OutEdgeIter(u, g[u].begin()), cellclustering::OutEdgeIter(u, g[u].end())};
    }
    inline std::size_t out_degree(cellclustering::IndexType u, const cellclustering::Graph& g) {
        return g[u].size();
    }
    inline cellclustering::IndexType source(const cellclustering::Edge& e, const cellclustering::Graph&) {
        return e.src;
    }
    inline cellclustering::IndexType target(const cellclustering::Edge& e, const cellclustering::Graph&) {
        return e.entry->first;
    }

    // ---------------------------------------------------------------- EdgeListGraph
    inline std::pair<cellclustering::EdgeIter, cellclustering::EdgeIter> edges(const cellclustering::Graph& g) {
        return {cellclustering::EdgeIter(&g, 0), cellclustering::EdgeIter(&g, g.size())};
    }
    inline std::size_t num_edges(const cellclustering::Graph& g) {
        std::size_t n = 0;
        for (cellclustering::IndexType u = 0; u < g.size(); ++u)
            for (const auto& e : g[u])
                n += (e.first >= u);
        return n;
    }

    // ---------------------------------------------------------------- vertex_index
    template <> struct property_map<cellclustering::Graph, vertex_index_t> {
        using type       = typed_identity_property_map<cellclustering::IndexType>;
        using const_type = type;
    };
    inline typed_identity_property_map<cellclustering::IndexType> get(vertex_index_t, const cellclustering::Graph&) {
        return {};
    }
    inline cellclustering::IndexType get(vertex_index_t, const cellclustering::Graph&, cellclustering::IndexType v) {
        return v;
    }

} // namespace boost

#endif // CELLCLUSTERING_GRAPH_BOOST_ADAPTOR_HPP
