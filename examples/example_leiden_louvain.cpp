// Usage: CellClusteringExampleLeidenLouvain [data directory]
// Compares Louvain and Leiden community detection (runLouvain, runLeiden) on 2D embeddings of the
// MNIST test set (10,000 handwritten digits), one t-SNE and one UMAP embedding.
// For each embedding it builds the PhenoGraph graph (kNN, Jaccard kernel, symmetrized) once and
// runs both algorithms on it. It prints modularity, run time, number of restarts, number of
// clusters, agreement with the digit labels (adjusted Rand index) and the number of disconnected
// communities, and writes
//   example_leiden_louvain_<embedding>_01_truth.png    colored by digit
//   example_leiden_louvain_<embedding>_02_louvain.png  colored by Louvain community
//   example_leiden_louvain_<embedding>_03_leiden.png   colored by Leiden community
// to the working directory.
//
// The input files are written by generate_mnist_embedding.py:
//   mnist_tsne.bin, mnist_umap.bin  N x 2 little-endian float32, row-major
//   mnist_labels.bin                N uint8 digit labels
// They are read from the given directory, by default CELLCLUSTERING_EXAMPLES_DIR if the build defines
// it, otherwise the working directory.

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cellclustering/graph.hpp>
#include <cellclustering/leiden.hpp>
#include <cellclustering/louvain.hpp>
#include <cellclustering/neighbors.hpp>
#include <cellclustering/options.hpp>
#include <cellclustering/types.hpp>

#ifndef CELLCLUSTERING_EXAMPLES_DIR
#define CELLCLUSTERING_EXAMPLES_DIR "."
#endif

namespace {

    namespace fs = std::filesystem;

    constexpr std::size_t nDim = 2;

    struct RGB {
        unsigned char r;
        unsigned char g;
        unsigned char b;
    };

    struct Comparison {
        std::string name;
        cellclustering::CommunitiesResult res;
        double seconds = 0;
    };

    std::vector<std::size_t> loadLabels(const fs::path& filename);
    std::vector<float> loadEmbedding(const fs::path& filename, std::size_t count);
    void compareOnEmbedding(const std::string& name, const std::vector<float>& X,
                            const std::vector<std::size_t>& truth);

    void plotScatter(const std::vector<float>& X, const std::vector<RGB>& colors, const std::string& filename);
    std::vector<RGB> assignClusterColors(const std::vector<std::size_t>& clusterIds);
    double adjustedRandIndex(const std::vector<std::size_t>& a, const std::vector<std::size_t>& b);
    std::size_t countDisconnected(const cellclustering::Graph& graph, const std::vector<std::size_t>& communities);

} // namespace

int main(int argc, char* argv[]) {
    const fs::path dataDir = argc > 1 ? fs::path(argv[1]) : fs::path(CELLCLUSTERING_EXAMPLES_DIR);

    try {
        const std::vector<std::size_t> labels = loadLabels(dataDir / "mnist_labels.bin");
        const std::size_t n                   = labels.size();
        std::cout << "MNIST test set: " << n << " digits, read from " << dataDir.string() << "\n";

        for (const char* embedding : {"tsne", "umap"}) {
            const auto X = loadEmbedding(dataDir / (std::string("mnist_") + embedding + ".bin"), n);
            compareOnEmbedding(embedding, X, labels);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n"
                  << "Generate the input files with generate_mnist_embedding.py and pass their directory.\n";
        return 1;
    }

    return 0;
}

namespace {

    // ---------------------------------------------------------------- input

    std::vector<std::size_t> loadLabels(const fs::path& filename) {
        std::ifstream file(filename, std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot open " + filename.string());

        const std::vector<std::uint8_t> raw((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (raw.empty())
            throw std::runtime_error(filename.string() + " is empty");
        return {raw.begin(), raw.end()};
    }

    // `count` points of `nDim` float32 values each, row-major
    std::vector<float> loadEmbedding(const fs::path& filename, const std::size_t count) {
        static_assert(sizeof(float) == 4, "the embedding files hold float32 values");
        static_assert(std::endian::native == std::endian::little, "the embedding files are little-endian");

        std::ifstream file(filename, std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot open " + filename.string());

        std::vector<float> X(count * nDim);
        file.read(reinterpret_cast<char*>(X.data()), static_cast<std::streamsize>(X.size() * sizeof(float)));
        if (!file || file.peek() != std::ifstream::traits_type::eof())
            throw std::runtime_error(filename.string() + " does not hold " + std::to_string(count) + " points of " +
                                     std::to_string(nDim) + " float32 values");
        return X;
    }

    // ---------------------------------------------------------------- comparison

    void compareOnEmbedding(const std::string& name, const std::vector<float>& X,
                            const std::vector<std::size_t>& truth) {
        const std::size_t nSamples = truth.size();
        const auto dataMatrix      = cellclustering::DenseMatrixView(X, nSamples, nDim);
        const std::string prefix   = "example_leiden_louvain_" + name + "_";

        std::cout << "\n==== " << name << " embedding\n";
        plotScatter(X, assignClusterColors(truth), prefix + "01_truth.png");

        cellclustering::Options opt;
        opt.k    = 15;
        opt.seed = 1;

        auto secondsSince = [](const std::chrono::steady_clock::time_point tic) {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
        };

        // The graph is shared: only community detection differs between the two runs.
        auto tic                            = std::chrono::steady_clock::now();
        const cellclustering::KnnResult knn = cellclustering::findNeighbors(dataMatrix, opt);
        std::cout << "kNN (k = " << opt.k << ") in " << secondsSince(tic) << " s\n";

        // Undirected graph, every edge stored in both rows, as runLouvain and runLeiden require
        tic = std::chrono::steady_clock::now();
        const cellclustering::Graph graph =
            cellclustering::symmetrize(cellclustering::jaccardKernel(knn, opt.nJobs), /*prune=*/false);
        std::cout << "Jaccard graph in " << secondsSince(tic) << " s\n\n";

        std::vector<Comparison> runs;

        tic          = std::chrono::steady_clock::now();
        auto louvain = cellclustering::runLouvain(graph, opt);
        runs.push_back({"louvain", std::move(louvain), secondsSince(tic)});

        tic         = std::chrono::steady_clock::now();
        auto leiden = cellclustering::runLeiden(graph, opt);
        runs.push_back({"leiden", std::move(leiden), secondsSince(tic)});

        plotScatter(X, assignClusterColors(runs[0].res.communities), prefix + "02_louvain.png");
        plotScatter(X, assignClusterColors(runs[1].res.communities), prefix + "03_leiden.png");

        // ---- comparison table
        std::cout << std::left << std::setw(10) << "algo" << std::right << std::setw(10) << "Q" << std::setw(10)
                  << "time [s]" << std::setw(8) << "runs" << std::setw(10) << "clusters" << std::setw(14)
                  << "ARI (digits)" << std::setw(16) << "disconnected" << "\n";
        for (const auto& run : runs) {
            const auto& c = run.res.communities;
            std::map<std::size_t, std::size_t> sizes;
            for (auto label : c)
                ++sizes[label];

            std::cout << std::left << std::setw(10) << run.name << std::right << std::fixed << std::setprecision(4)
                      << std::setw(10) << run.res.Q << std::setw(10) << run.seconds << std::setw(8) << run.res.runs
                      << std::setw(10) << sizes.size() << std::setw(14) << adjustedRandIndex(c, truth) << std::setw(16)
                      << countDisconnected(graph, c) << "\n";
        }

        std::cout << "\nAgreement Louvain vs. Leiden (ARI): "
                  << adjustedRandIndex(runs[0].res.communities, runs[1].res.communities) << "\n";

        for (const auto& run : runs) {
            std::map<std::size_t, std::size_t> sizes;
            for (auto label : run.res.communities)
                ++sizes[label];
            std::cout << run.name << " cluster sizes:";
            for (const auto& [label, count] : sizes)
                std::cout << " " << count;
            std::cout << "\n";
        }
    }

    // Adjusted Rand index of two labelings: 1 for identical partitions, ~0 for random agreement.
    double adjustedRandIndex(const std::vector<std::size_t>& a, const std::vector<std::size_t>& b) {
        std::map<std::pair<std::size_t, std::size_t>, double> joint;
        std::map<std::size_t, double> rowSums;
        std::map<std::size_t, double> colSums;
        for (std::size_t i = 0; i < a.size(); ++i) {
            ++joint[{a[i], b[i]}];
            ++rowSums[a[i]];
            ++colSums[b[i]];
        }

        auto pairs   = [](double n) { return n * (n - 1) / 2; };
        double index = 0, sumA = 0, sumB = 0;
        for (const auto& [ab, n] : joint)
            index += pairs(n);
        for (const auto& [label, n] : rowSums)
            sumA += pairs(n);
        for (const auto& [label, n] : colSums)
            sumB += pairs(n);

        const double expected = sumA * sumB / pairs(static_cast<double>(a.size()));
        const double maximum  = (sumA + sumB) / 2;
        return maximum == expected ? 1.0 : (index - expected) / (maximum - expected);
    }

    // Number of communities whose points do not form a connected subgraph of `graph`.
    // Louvain can produce such communities; Leiden's refinement step prevents them.
    std::size_t countDisconnected(const cellclustering::Graph& graph, const std::vector<std::size_t>& communities) {
        std::vector<std::size_t> parent(graph.size());
        std::iota(parent.begin(), parent.end(), std::size_t{0});
        auto find = [&](std::size_t x) {
            while (parent[x] != x)
                x = parent[x] = parent[parent[x]];
            return x;
        };

        for (std::size_t i = 0; i < graph.size(); ++i)
            for (const auto& [j, w] : graph[i])
                if (w > 0 && communities[i] == communities[j])
                    parent[find(i)] = find(j);

        std::map<std::size_t, std::size_t> root; // community -> root of its first point
        std::map<std::size_t, bool> disconnected;
        for (std::size_t i = 0; i < graph.size(); ++i) {
            const auto [it, inserted] = root.emplace(communities[i], find(i));
            if (!inserted && it->second != find(i))
                disconnected[communities[i]] = true;
        }
        return disconnected.size();
    }

    // ---------------------------------------------------------------- plotting

    void plotScatter(const std::vector<float>& X, const std::vector<RGB>& colors, const std::string& filename) {
        constexpr int width         = 800;
        constexpr int height        = 800;
        constexpr int radius        = 2;
        constexpr int imgSize       = width * height * 3;
        const std::size_t numPoints = X.size() / 2;
        const bool hasColors        = colors.size() == numPoints;

        constexpr unsigned char defaultR = 30;
        constexpr unsigned char defaultG = 100;
        constexpr unsigned char defaultB = 200;

        std::vector<unsigned char> image(imgSize, 255);

        // Determine plot bounds
        float xmin = X[0], xmax = X[0];
        float ymin = X[1], ymax = X[1];
        for (std::size_t i = 0; i < numPoints; ++i) {
            xmin = std::min(xmin, X[i * 2]);
            xmax = std::max(xmax, X[i * 2]);
            ymin = std::min(ymin, X[i * 2 + 1]);
            ymax = std::max(ymax, X[i * 2 + 1]);
        }

        constexpr float margin = 0.05f;
        const float dx         = (xmax - xmin) * margin;
        const float dy         = (ymax - ymin) * margin;

        xmin -= dx;
        xmax += dx;
        ymin -= dy;
        ymax += dy;

        // Plot points
        for (std::size_t i = 0; i < numPoints; ++i) {
            const int px = static_cast<int>((X[i * 2] - xmin) / (xmax - xmin) * (width - 1));
            const int py = static_cast<int>((ymax - X[i * 2 + 1]) / (ymax - ymin) * (height - 1));

            // Draw a small filled circle
            for (int y = -radius; y <= radius; ++y) {
                for (int x = -radius; x <= radius; ++x) {
                    if (x * x + y * y <= radius * radius) {
                        const int xx = px + x;
                        const int yy = py + y;

                        if (xx >= 0 && xx < width && yy >= 0 && yy < height) {
                            const std::size_t idx = (static_cast<std::size_t>(yy) * width + xx) * 3;

                            image[idx]     = hasColors ? colors[i].r : defaultR;
                            image[idx + 1] = hasColors ? colors[i].g : defaultG;
                            image[idx + 2] = hasColors ? colors[i].b : defaultB;
                        }
                    }
                }
            }
        }

        if (stbi_write_png(filename.c_str(), width, height, 3, image.data(), width * 3) == 0)
            throw std::runtime_error("cannot write " + filename);
        std::cout << "wrote " << filename << "\n";
    }

    std::vector<RGB> assignClusterColors(const std::vector<std::size_t>& clusterIds) {
        static const std::vector<RGB> palette = {
            {230, 25, 75},   // Red
            {60, 180, 75},   // Green
            {0, 130, 200},   // Blue
            {245, 130, 48},  // Orange
            {145, 30, 180},  // Purple
            {70, 240, 240},  // Cyan
            {240, 50, 230},  // Magenta
            {210, 245, 60},  // Lime
            {250, 190, 190}, // Pink
            {0, 128, 128},   // Teal
            {230, 190, 255}, // Lavender
            {170, 110, 40}   // Brown
        };

        std::unordered_map<std::size_t, RGB> clusterColors;
        std::vector<RGB> pointColors;
        pointColors.reserve(clusterIds.size());

        for (const auto clusterId : clusterIds) {
            auto [it, inserted] = clusterColors.try_emplace(clusterId, palette[clusterColors.size() % palette.size()]);
            pointColors.push_back(it->second);
        }

        return pointColors;
    }

} // namespace
