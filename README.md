# CellClustering

A small C++20 library implementing several (as of now just one) cell clustering algorithms:

- PhenoGraph ([Levine et al., Cell 2015](https://doi.org/10.1016/j.cell.2015.05.047))
  - kNN graph `->` Jaccard (or Gaussian) weights `->` symmetrization `->` community detection
  - other implementation: [dpeerlab/PhenoGraph](https://github.com/dpeerlab/PhenoGraph)

## Build

```sh
cmake -B build -S . "-DCMAKE_TOOLCHAIN_FILE=[path to vcpkg]/scripts/buildsystems/vcpkg.cmake"
cmake --build build
```

or

```sh
export VCPKG_ROOT=/path/to/vcpkg
cmake --preset default
cmake --build --preset default
ctest --preset default
```

## Usage

```cpp
#include <cellclustering/cellclustering.hpp>

cellclustering::Options opt;
opt.k = 30;
opt.nnMetric = cellclustering::Metric::Cosine;
opt.nnMethod = cellclustering::NNMethod::Annoy;
opt.seed = 1;

// X is a row-major std::vector<float> of size nSamples * nDim
const auto dataMatrix = cellclustering::DenseMatrixView(X, nSamples, nDim);
const cellclustering::PhenographResult r = cellclustering::phenograph(dataMatrix, opt);
// r.communities : one label per row, outliers marked with cellclustering::NOT_ASSIGNED
// r.graph       : std::optional<cellclustering::Graph>, set if opt.returnGraph;
//                 graph[i] holds {j, weight} entries (see Graph symmetrization below)
// r.Q           : modularity (for Leiden: the quality set by leidenParams.quality)
```

If the kNN graph is already computed, pass a `cellclustering::KnnResult` instead of the data matrix: `cellclustering::phenograph(knn, opt)`.

## Options
Similar to the options from the Python implementation in [dpeerlab/PhenoGraph](https://github.com/dpeerlab/PhenoGraph):

| `Options` | Default | Notes |
|---|---|---|
| `nnMethod` | `HNSW` | [`HNSW`](https://github.com/nmslib/hnswlib), [`Annoy`](https://github.com/spotify/annoy), [`KMKNN`](https://github.com/knncolle/knncolle_kmknn) (approximate or exact depending on backend), `BruteForce` (exact) |
| `nnMetric` | `Euclidean` | `Euclidean`, `Manhattan`, `Cosine` |
| `k` | 30 | number of nearest neighbors (must be >= 1 and smaller than the number of points) |
| `clusteringAlgo` | `Louvain` | [`Louvain`](https://en.wikipedia.org/wiki/Louvain_method), [`Leiden`](https://en.wikipedia.org/wiki/Leiden_algorithm) (Louvain optimizes modularity, Leiden modularity, RB or CPM, see `leidenParams.quality`) |
| `directed`, `prune` | `false`, `false` | `prune` forces `directed = false`; see [Graph symmetrization](#graph-symmetrization) |
| `minClusterSize` | 10 | clusters with size **<=** it are labelled `NOT_ASSIGNED` (`std::numeric_limits<std::size_t>::max()`) |
| `jaccard` | `true` | `false` -> Gaussian kernel, sigma 1 |
| `returnGraph` | `true` | whether the graph is returned with the clustering |
| `nJobs` | -1 | `< 0` -> all hardware threads, `0` -> single thread, `> 0` -> `min(nJobs, hardware threads)` |
| `louvainParams.qTol`, `louvainParams.timeLimit` | 1e-3, 2000 s | restart policy as `runlouvain`; a restart is accepted if it beats the best Q by more than `qTol` |
| `louvainParams.maxRuns`, `louvainParams.patience` | 100, 20 | stop after `maxRuns` runs, or `patience` runs without acceptance |
| `leidenParams.quality` | `Modularity` | `Modularity`; `RB` (Reichardt–Bornholdt, configuration null model, `H = Σ_ij (A_ij − γ·k_i·k_j/2m)·δ(c_i, c_j) = Σ_c [2·e_c − γ·K_c²/(2m)]`, the value leidenalg's `RBConfigurationVertexPartition` reports); `CPM` (Constant Potts Model, `H = Σ_c [e_c − γ·C(n_c, 2)]`; leidenalg's `CPMVertexPartition` has the same optima but reports 2H on undirected graphs). `e_c`: edge weight inside community c, `K_c`: its total degree, `n_c`: its size, `m`: total edge weight. Q is the quality optimized, so for RB and CPM `qTol` is in units of edge weight |
| `leidenParams.resolution` | 1.0 | resolution γ >= 0 of RB and CPM; larger -> smaller communities. RB: γ = 1 gives the modularity optima. CPM: communities need an edge density above γ; not scale invariant, so it must match the edge weights (Jaccard weights are <= 1, so γ = 1 gives singletons). Ignored for modularity |
| `leidenParams.theta` | 0.01 | randomness of the Leiden refinement step (in units of edge weight); `0` -> greedy |
| `leidenParams.nIterations` | -1 | Leiden iterations per run, each continuing from the previous result; `-1` -> until the partition no longer changes |
| `leidenParams.qTol`, `.timeLimit`, `.maxRuns`, `.patience` | 1e-3, 2000 s, 100, 20 | same restart policy as for Louvain |
| `hnsw` (`numLinks`, `efConstruction`, `efSearch`) | 16, 200, 10 | hnswlib settings; `numLinks` is the `M` parameter |
| `annoy` (`nTrees`, `searchK`) | 50, -1 | `searchK = -1` -> Annoy default |
| `kmknn` (`power`) | 0.5 | number of cluster centers is `n^power`, power in (0, 1] |
| `seed` | none | seeds ANN builds and Louvain/Leiden restarts |
| `verbose` | `false` | progress messages on stderr |

### Graph symmetrization
Louvain and Leiden work on undirected graphs, so community detection always runs on a symmetrized version of the weighted kNN graph `G` (Jaccard or Gaussian weights). `directed` only changes which graph is returned:

| Options | Graph Louvain/Leiden runs on | Returned `graph` |
|---|---|---|
| `directed = false`, `prune = false` | `(G + Gᵀ) / 2` (average) | the same symmetric graph |
| `directed = false`, `prune = true` | `G ∘ Gᵀ` (product, only mutual neighbors) | the same symmetric graph |
| `directed = true` | `(G + Gᵀ) / 2` (average) | the directed kNN graph `G` |

`directed = true` and `directed = false, prune = false` therefore give the same communities and modularity.

## Third-party libraries
- [boostorg/graph](https://github.com/boostorg/graph) for graph handling, specifically Louvain community detection (Leiden is implemented on top of it in `src/leiden_clustering.hpp`, following [Traag, Waltman & van Eck (2019)](https://doi.org/10.1038/s41598-019-41695-z))
- [knncolle/knncolle](https://github.com/knncolle/knncolle) wraps [`HNSW`](https://github.com/knncolle/knncolle_hnsw), [`Annoy`](https://github.com/knncolle/knncolle_annoy) and [`KMKNN`](https://github.com/knncolle/knncolle_kmknn) nearest neighbor search
