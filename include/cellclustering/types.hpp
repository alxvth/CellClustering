/*
 * Copyright (c) 2026 Alexander Vieth
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef CELLCLUSTERING_TYPES_HPP
#define CELLCLUSTERING_TYPES_HPP

#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>

#include "cellclustering/basic_types.hpp"

namespace cellclustering {

    // Non-owning view of a dense, row-major (n_rows x n_cols) matrix.
    class DenseMatrixView {
    public:
        DenseMatrixView() = delete;
        explicit DenseMatrixView(const DataType* data, const std::size_t rows, const std::size_t cols)
            : dataPtr(data), nRows(rows), nCols(cols) {}

        explicit DenseMatrixView(const std::vector<DataType>& data, const std::size_t rows, const std::size_t cols)
            : dataPtr(data.data()), nRows(rows), nCols(cols) {
            assert(data.size() == rows * cols);
        }

        const DataType* data() const noexcept {
            return dataPtr;
        }
        std::size_t rows() const noexcept {
            return nRows;
        }
        std::size_t cols() const noexcept {
            return nCols;
        }
        const DataType* row(const std::size_t i) const noexcept {
            return dataPtr + i * nCols;
        }

    private:
        const DataType* dataPtr = nullptr;
        std::size_t nRows{};
        std::size_t nCols{};
    };

    // k-nearest-neighbour result, self excluded. Row-major n_rows x k.
    // Rows are ordered by increasing distance.
    struct KnnResult {
        std::size_t k = 0;
        std::vector<EdgeList> neighborList;

        std::size_t nRows() const {
            return neighborList.size();
        };
    };

    struct CommunitiesResult {
        std::vector<IndexType> communities; // labels 0..C-1
        double Q = 0;                       // quality value: modularity, or for Leiden the LeidenQuality optimized
        int runs = 0;
    };

    struct PhenographResult {
        // One label per input data point.
        // std::numeric_limits<IndexType>::max marks outliers (members of small clusters).
        // Empty when clustering_algo == None.
        std::vector<IndexType> communities;
        // Kernel graph: directed kNN rows if opt.directed, otherwise the symmetric graph
        // (every edge stored in both rows) that community detection ran on.
        std::optional<Graph> graph;
        // Modularity (for Leiden: the LeidenQuality optimized) of the (unfiltered) Louvain or Leiden partition
        // on `graph` (on its symmetrization if directed); NaN if no clustering was run.
        double Q = 0;
    };

} // namespace cellclustering

#endif // CELLCLUSTERING_TYPES_HPP
