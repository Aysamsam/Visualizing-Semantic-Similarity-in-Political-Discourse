"""
02_analysis.py
==============
Clustering, semantic similarity, and visualisation of Word2Vec models.

This script loads the pre-trained Word2Vec models produced by
``01_preprocessing_and_training.py`` and performs three analyses:

    A. t-SNE dimensionality reduction + k-Means clustering
       → identifies dominant thematic clusters in each year's vocabulary
       → saved as: outputs/figures/clusters_2016.png
                   outputs/figures/clusters_2024.png

    B. Cross-model word similarity and PCA visualisation
       → compares the nearest neighbours of target words across years
       → saved as: outputs/figures/word_vectors_pca.png

    C. Semantic similarity networks
       → graphs the cosine-similarity neighbourhood of key political terms
       → saved as: outputs/figures/similarity_network_2016.png
                   outputs/figures/similarity_network_2024.png

Usage
-----
    python src/02_analysis.py

All figures are written to ``outputs/figures/`` as PNG files.
No interactive display window is opened.

Dependencies
------------
    gensim, numpy, scikit-learn, matplotlib, networkx
    (see requirements.txt for versions)

See Also
--------
    CODEBOOK.md — full parameter definitions and methodological notes
    README.md   — project overview and reproduction instructions
"""

import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")       # Non-interactive backend — works on servers / CI
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# ---------------------------------------------------------------------------
# Configuration — edit these paths/parameters if needed
# ---------------------------------------------------------------------------

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")

MODEL_PATHS = {
    "2016": os.path.join(MODELS_DIR, "word2vec_model1_2016.model"),
    "2024": os.path.join(MODELS_DIR, "word2vec_model_2024.model"),
}

# --- Clustering parameters (see CODEBOOK.md §4–5) ---
TSNE_PARAMS = {
    "n_components": 2,
    "perplexity":   30,
    "random_state": 42,
}
KMEANS_PARAMS = {
    "n_clusters":   10,   # Number of thematic clusters per model
    "random_state": 42,
}

# --- Similarity analysis parameters (see CODEBOOK.md §6) ---
TOPN_SIMILAR = 10         # Nearest neighbours per central word

# Words selected for cross-model similarity comparison (see CODEBOOK.md §7)
WORDS_TO_COMPARE = ["america", "economy", "israel", "support", "war"]

# Central words for semantic network graphs (see CODEBOOK.md §6)
CENTRAL_WORDS = [
    "people", "great", "support", "fight", "america", "change", "strong",
    "stop", "oil", "energy", "smart", "build", "challenge", "proud",
    "freedom", "action", "wealthy", "mistake", "global", "elected",
    "control", "policy", "international", "border", "iran", "israel",
    "russia", "china", "syria", "iraq", "victory", "truth", "business",
]


# ---------------------------------------------------------------------------
# Helper: load models
# ---------------------------------------------------------------------------

def load_models() -> dict[str, Word2Vec]:
    """Load pre-trained Word2Vec models for 2016 and 2024.

    Returns
    -------
    dict[str, Word2Vec]
        Keys are ``"2016"`` and ``"2024"``.

    Raises
    ------
    FileNotFoundError
        If a model file does not exist.  Run ``01_preprocessing_and_training.py``
        first, or ensure the ``models/`` directory contains the expected files.
    """
    models = {}
    for year, path in MODEL_PATHS.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model not found: {path}\n"
                "Run 01_preprocessing_and_training.py first, or place the "
                "pre-trained models in the models/ directory."
            )
        models[year] = Word2Vec.load(path)
        vocab_size = len(models[year].wv.key_to_index)
        print(f"  Loaded {year} model — vocabulary: {vocab_size:,} words")
    return models


# ---------------------------------------------------------------------------
# A. t-SNE + k-Means clustering
# ---------------------------------------------------------------------------

def get_embeddings_and_vocab(
    model: Word2Vec,
) -> tuple[list[str], np.ndarray]:
    """Extract the full vocabulary and embedding matrix from a Word2Vec model.

    Parameters
    ----------
    model : Word2Vec
        A trained Gensim Word2Vec model.

    Returns
    -------
    vocab : list[str]
        Ordered list of words in the model vocabulary.
    embeddings : np.ndarray
        Array of shape ``(vocab_size, vector_size)``.
    """
    vocab = list(model.wv.key_to_index.keys())
    embeddings = np.array([model.wv[word] for word in vocab])
    return vocab, embeddings


def reduce_dimensionality(embeddings: np.ndarray) -> np.ndarray:
    """Reduce high-dimensional embeddings to 2D using t-SNE.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape ``(n_words, vector_size)``.

    Returns
    -------
    np.ndarray
        Shape ``(n_words, 2)`` — 2D t-SNE coordinates.

    Notes
    -----
    t-SNE parameters are defined in ``TSNE_PARAMS`` (see CODEBOOK.md §4).
    The ``perplexity`` must be less than the number of samples; with very
    small corpora this may need to be reduced.
    """
    tsne = TSNE(**TSNE_PARAMS)
    return tsne.fit_transform(embeddings)


def cluster_embeddings(reduced_embeddings: np.ndarray) -> np.ndarray:
    """Assign cluster labels to 2D embeddings using k-Means.

    Parameters
    ----------
    reduced_embeddings : np.ndarray
        Shape ``(n_words, 2)`` — typically the output of ``reduce_dimensionality``.

    Returns
    -------
    np.ndarray
        Integer cluster label array of shape ``(n_words,)``.

    Notes
    -----
    k-Means parameters are defined in ``KMEANS_PARAMS`` (see CODEBOOK.md §5).
    """
    kmeans = KMeans(**KMEANS_PARAMS)
    return kmeans.fit_predict(reduced_embeddings)


def map_words_to_clusters(
    vocab: list[str], clusters: np.ndarray
) -> dict[int, list[str]]:
    """Map each vocabulary word to its assigned cluster.

    Parameters
    ----------
    vocab : list[str]
        Ordered vocabulary list.
    clusters : np.ndarray
        Cluster labels, aligned with ``vocab``.

    Returns
    -------
    dict[int, list[str]]
        Keys are cluster indices (0 … n_clusters−1);
        values are lists of words assigned to that cluster.
    """
    cluster_map: dict[int, list[str]] = defaultdict(list)
    for word, cluster in zip(vocab, clusters):
        cluster_map[cluster].append(word)
    return dict(cluster_map)


def display_themes(themes: dict[int, list[str]], year: str) -> None:
    """Print the top words for each cluster to stdout.

    Parameters
    ----------
    themes : dict[int, list[str]]
        Cluster → word list mapping.
    year : str
        Label for the model year (used in the printed header).
    """
    print(f"\nDominant themes for {year} model:")
    for cluster_id in sorted(themes):
        top_words = ", ".join(themes[cluster_id][:10])
        print(f"  Cluster {cluster_id:2d}: {top_words}")


def visualise_clusters(
    reduced_embeddings: np.ndarray,
    clusters: np.ndarray,
    title: str,
    save_path: str,
) -> None:
    """Save a 2D scatter plot of t-SNE embeddings coloured by cluster label.

    Parameters
    ----------
    reduced_embeddings : np.ndarray
        Shape ``(n_words, 2)`` — t-SNE coordinates.
    clusters : np.ndarray
        Cluster labels aligned with ``reduced_embeddings``.
    title : str
        Plot title.
    save_path : str
        File path where the PNG figure will be saved.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(
        reduced_embeddings[:, 0],
        reduced_embeddings[:, 1],
        c=clusters,
        cmap="tab10",
        s=15,
        alpha=0.7,
    )
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("t-SNE Dimension 1", fontsize=11)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=11)
    plt.colorbar(scatter, ax=ax, label="Cluster")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def run_clustering_analysis(models: dict[str, Word2Vec]) -> None:
    """Run t-SNE reduction and k-Means clustering for both models.

    Prints cluster themes to stdout and saves scatter plots to
    ``outputs/figures/``.

    Parameters
    ----------
    models : dict[str, Word2Vec]
        Loaded models for each year.
    """
    print("\n" + "=" * 60)
    print("A. t-SNE CLUSTERING ANALYSIS")
    print("=" * 60)

    for year, model in models.items():
        print(f"\nProcessing {year} model...")

        vocab, embeddings = get_embeddings_and_vocab(model)
        print(f"  Running t-SNE on {len(vocab):,} word vectors...")
        reduced = reduce_dimensionality(embeddings)

        print(f"  Running k-Means (k={KMEANS_PARAMS['n_clusters']})...")
        cluster_labels = cluster_embeddings(reduced)

        themes = map_words_to_clusters(vocab, cluster_labels)
        display_themes(themes, year)

        save_path = os.path.join(FIGURES_DIR, f"clusters_{year}.png")
        visualise_clusters(
            reduced,
            cluster_labels,
            title=f"Dominant Themes in {year} Campaign (t-SNE + k-Means, k={KMEANS_PARAMS['n_clusters']})",
            save_path=save_path,
        )


# ---------------------------------------------------------------------------
# B. Word similarity comparison and PCA visualisation
# ---------------------------------------------------------------------------

def compare_word_similarity(
    models: dict[str, Word2Vec],
    word: str,
    topn: int = TOPN_SIMILAR,
) -> None:
    """Print the most similar words to ``word`` in each model.

    Parameters
    ----------
    models : dict[str, Word2Vec]
        Loaded models for each year.
    word : str
        Query word.
    topn : int
        Number of nearest neighbours to retrieve (see CODEBOOK.md §6).
    """
    print(f"\n  Word: '{word}'")
    for year, model in models.items():
        if word not in model.wv:
            print(f"    [{year}] '{word}' not in vocabulary — skipped.")
            continue
        similar = model.wv.most_similar(word, topn=topn)
        print(f"    [{year}] most similar: " + ", ".join(f"{w} ({s:.4f})" for w, s in similar))


def visualise_word_vectors_pca(
    models: dict[str, Word2Vec],
    word_list: list[str],
    save_path: str,
) -> None:
    """Project selected word vectors from both models into a shared 2D PCA space.

    Vectors from the 2016 model are plotted in blue; 2024 in red.

    Parameters
    ----------
    models : dict[str, Word2Vec]
        Loaded models for each year.
    word_list : list[str]
        Words to visualise.
    save_path : str
        File path where the PNG figure will be saved.

    Notes
    -----
    The two embedding spaces are **not aligned** before PCA (see CODEBOOK.md §7).
    Distances between the blue and red point groups are not directly
    interpretable as semantic change.
    """
    vectors_by_year: dict[str, list[np.ndarray]] = {}
    present_words_by_year: dict[str, list[str]] = {}

    for year, model in models.items():
        present = [w for w in word_list if w in model.wv]
        vectors_by_year[year] = [model.wv[w] for w in present]
        present_words_by_year[year] = present

    years = list(models.keys())
    all_vectors = np.array(vectors_by_year[years[0]] + vectors_by_year[years[1]])

    if all_vectors.shape[0] < 2:
        print("  Not enough words present in both models for PCA — skipped.")
        return

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(all_vectors)

    split = len(vectors_by_year[years[0]])
    colours = {"2016": "steelblue", "2024": "tomato"}

    fig, ax = plt.subplots(figsize=(10, 7))

    for i, year in enumerate(years):
        idx_start = 0 if i == 0 else split
        idx_end   = split if i == 0 else len(reduced)
        pts = reduced[idx_start:idx_end]
        words = present_words_by_year[year]

        ax.scatter(pts[:, 0], pts[:, 1], color=colours[year], label=f"{year} model", zorder=3)
        for j, word in enumerate(words):
            ax.annotate(
                word,
                (pts[j, 0], pts[j, 1]),
                textcoords="offset points",
                xytext=(5, 3),
                fontsize=9,
                color=colours[year],
            )

    ax.set_title("Word Vector Comparison — 2016 vs. 2024 (PCA)", fontsize=13)
    ax.set_xlabel("PC 1", fontsize=11)
    ax.set_ylabel("PC 2", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def run_similarity_analysis(models: dict[str, Word2Vec]) -> None:
    """Run cross-model word similarity comparison and PCA visualisation.

    Parameters
    ----------
    models : dict[str, Word2Vec]
        Loaded models for each year.
    """
    print("\n" + "=" * 60)
    print("B. WORD SIMILARITY COMPARISON")
    print("=" * 60)

    for word in WORDS_TO_COMPARE:
        compare_word_similarity(models, word)

    pca_path = os.path.join(FIGURES_DIR, "word_vectors_pca.png")
    print(f"\n  Generating PCA visualisation for: {WORDS_TO_COMPARE}")
    visualise_word_vectors_pca(models, WORDS_TO_COMPARE, pca_path)


# ---------------------------------------------------------------------------
# C. Semantic similarity networks
# ---------------------------------------------------------------------------

def build_similarity_graph(
    model: Word2Vec,
    central_words: list[str],
    topn: int = TOPN_SIMILAR,
) -> nx.Graph:
    """Build a semantic similarity graph from a Word2Vec model.

    Central words are connected to their ``topn`` nearest neighbours
    by edges weighted by cosine similarity.

    Parameters
    ----------
    model : Word2Vec
        A trained Gensim Word2Vec model.
    central_words : list[str]
        Words that serve as hub nodes in the graph.
    topn : int
        Number of neighbours per central word (see CODEBOOK.md §6).

    Returns
    -------
    nx.Graph
        Undirected graph with node attribute ``"central"`` (bool) and
        edge attribute ``"weight"`` (float, cosine similarity).
    """
    G = nx.Graph()
    for word in central_words:
        if word not in model.wv:
            print(f"    '{word}' not in vocabulary — skipped.")
            continue
        G.add_node(word, central=True)
        for neighbour, similarity in model.wv.most_similar(word, topn=topn):
            G.add_node(neighbour, central=neighbour in central_words)
            G.add_edge(word, neighbour, weight=similarity)
    return G


def plot_similarity_graph(
    G: nx.Graph,
    central_words: list[str],
    title: str,
    save_path: str,
) -> None:
    """Visualise a semantic similarity network and save to disk.

    Central (hub) words are drawn in red and larger; neighbour words
    are drawn in steelblue.

    Parameters
    ----------
    G : nx.Graph
        Graph produced by ``build_similarity_graph``.
    central_words : list[str]
        Hub words (highlighted in red).
    title : str
        Figure title.
    save_path : str
        File path where the PNG figure will be saved.
    """
    pos    = nx.spring_layout(G, seed=42)
    colors = ["tomato" if G.nodes[n].get("central") else "steelblue" for n in G.nodes]
    sizes  = [800 if G.nodes[n].get("central") else 200 for n in G.nodes]

    fig, ax = plt.subplots(figsize=(16, 14))
    nx.draw(
        G,
        pos,
        ax=ax,
        with_labels=True,
        node_color=colors,
        node_size=sizes,
        edge_color="lightgrey",
        font_size=8,
        font_weight="bold",
        alpha=0.85,
    )
    ax.set_title(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def run_network_analysis(models: dict[str, Word2Vec]) -> None:
    """Build and plot semantic similarity networks for both models.

    Parameters
    ----------
    models : dict[str, Word2Vec]
        Loaded models for each year.
    """
    print("\n" + "=" * 60)
    print("C. SEMANTIC SIMILARITY NETWORKS")
    print("=" * 60)

    for year, model in models.items():
        print(f"\n  Building graph for {year} model...")
        G = build_similarity_graph(model, CENTRAL_WORDS, topn=TOPN_SIMILAR)
        print(f"  Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

        save_path = os.path.join(FIGURES_DIR, f"similarity_network_{year}.png")
        plot_similarity_graph(
            G,
            central_words=CENTRAL_WORDS,
            title=f"{year} Model — Semantic Similarity Network (top-{TOPN_SIMILAR} neighbours)",
            save_path=save_path,
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all three analyses: clustering, similarity comparison, and networks."""

    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("Loading pre-trained models...")
    models = load_models()

    run_clustering_analysis(models)
    run_similarity_analysis(models)
    run_network_analysis(models)

    print("\n" + "=" * 60)
    print("Analysis complete.  All figures saved to:", FIGURES_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
