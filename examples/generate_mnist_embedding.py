# pip install numpy scikit-learn umap-learn

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_DIR = Path("mnist_data")

RANDOM_SEED = 42
N_COMPONENTS = 2
PCA_COMPONENTS = 50


# Official MNIST test set
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"

FILES = {
    "images": "t10k-images-idx3-ubyte.gz",
    "labels": "t10k-labels-idx1-ubyte.gz",
}


# --------------------------------------------------
# Download MNIST
# --------------------------------------------------

def download_file(filename):
    DATA_DIR.mkdir(exist_ok=True)

    path = DATA_DIR / filename

    if not path.exists():
        url = BASE_URL + filename
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)

    return path


def load_mnist_test():
    image_path = download_file(FILES["images"])
    label_path = download_file(FILES["labels"])

    with gzip.open(image_path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051

        images = np.frombuffer(
            f.read(), dtype=np.uint8
        ).reshape(n, rows * cols)

    with gzip.open(label_path, "rb") as f:
        magic, n_labels = struct.unpack(">II", f.read(8))
        assert magic == 2049

        labels = np.frombuffer(f.read(), dtype=np.uint8)

    assert len(images) == len(labels) == n_labels

    # Normalize pixel intensities to [0, 1]
    images = images.astype(np.float32) / 255.0

    return images, labels


# --------------------------------------------------
# Binary export format
# --------------------------------------------------

def export_embedding(filename, embedding):
    embedding = np.asarray(embedding, dtype="<f4")
    embedding.tofile(filename)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("Loading MNIST test data...")
    X, labels = load_mnist_test()

    print("Dataset:", X.shape)
    print("Labels:", labels.shape)

    # PCA preprocessing (recommended for t-SNE)
    print("Running PCA...")

    pca = PCA(
        n_components=PCA_COMPONENTS,
        random_state=RANDOM_SEED
    )

    X_reduced = pca.fit_transform(X)

    print("PCA output:", X_reduced.shape)

    # t-SNE
    print("Running t-SNE...")

    tsne = TSNE(
        n_components=N_COMPONENTS,
        perplexity=30,
        learning_rate="auto",
        max_iter=1000,
        init="pca",
        random_state=RANDOM_SEED,
        method="barnes_hut",
        verbose=1
    )

    tsne_embedding = tsne.fit_transform(X_reduced)

    print("t-SNE finished:", tsne_embedding.shape)

    # UMAP
    print("Running UMAP...")

    umap_model = umap.UMAP(
        n_components=N_COMPONENTS,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=RANDOM_SEED,
        verbose=True
    )

    umap_embedding = umap_model.fit_transform(X_reduced)

    print("UMAP finished:", umap_embedding.shape)

    # Export embeddings and labels
    export_embedding("mnist_tsne.bin", tsne_embedding)
    export_embedding("mnist_umap.bin", umap_embedding)

    labels.astype(np.uint8).tofile("mnist_labels.bin")

    print("Done!")


if __name__ == "__main__":
    main()
