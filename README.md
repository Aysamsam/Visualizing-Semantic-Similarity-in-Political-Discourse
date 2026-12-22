# Rhetorical Shift in Trump Campaign Speeches (2016 vs. 2024): A Word Embedding Analysis

> Note: This repository contains the original course-project version of the analysis (Word2Vec, CBOW, vector size 100, window 5, k = 10). The preprint reports a different configuration (Skip-gram, vector size 200, window 3, K = 6 for 2016 and K = 8 for 2024), which is not included here.

## Project Overview

This repository contains all data, code, and pre-trained models used to analyse thematic and semantic shifts in Donald Trump's campaign speeches between the 2016 and 2024 presidential election cycles. The analysis employs Word2Vec word embeddings, t-SNE dimensionality reduction, k-means clustering, and semantic similarity networks to identify changes in rhetorical framing across the two campaigns.

---

## Repository Structure

```
trump_rhetoric_analysis/
├── README.md                         # This file
├── requirements.txt                  # Python dependencies
├── CODEBOOK.md                       # Variable definitions, coding scheme, transformations
├── data/
│   ├── Donald-Trump_2016.txt         # Raw corpus: 2016 campaign speeches (7,677 lines, ~925 KB)
│   └── Donald-Trump_2024.txt         # Raw corpus: 2024 campaign speeches (3,358 lines, ~1.2 MB)
├── models/
│   ├── word2vec_model1_2016.model    # Pre-trained Word2Vec model — 2016 corpus
│   └── word2vec_model_2024.model     # Pre-trained Word2Vec model — 2024 corpus
├── src/
│   ├── 01_preprocessing_and_training.py  # Text cleaning pipeline and model training
│   └── 02_analysis.py                    # Clustering, similarity, and visualisation
└── outputs/
    └── figures/                      # All generated plots saved here
```

---

## Data

### Raw Corpora

| File | Year | Lines | Size | Description |
|------|------|-------|------|-------------|
| `Donald-Trump_2016.txt` | 2016 | 7,677 | ~925 KB | Full text of Donald Trump's public campaign speeches during the 2016 presidential election |
| `Donald-Trump_2024.txt` | 2024 | 3,358 | ~1.2 MB | Full text of Donald Trump's public campaign speeches during the 2024 presidential election |

Both files are plain text (UTF-8), one paragraph per line. Each speech is labelled with a header (e.g. `SPEECH 1`) within the file.

### Cleaned / Processed Data

Text cleaning is performed programmatically by `src/01_preprocessing_and_training.py`. No separate cleaned file is stored on disk; the cleaning pipeline is fully reproducible from the raw corpora. See `CODEBOOK.md` for the exact transformation steps applied.

---

## Pre-trained Models

| File | Vocabulary | Vector Size | Window | Min Count | Epochs |
|------|-----------|-------------|--------|-----------|--------|
| `word2vec_model1_2016.model` | 5,190 | 100 | 5 | 1 | 5 |
| `word2vec_model_2024.model` | 7,510 | 100 | 5 | 1 | 5 |

Models are saved in Gensim's native binary format and require Gensim ≥ 4.0 to load. See `requirements.txt` for the exact version used.

---

## Reproducing the Analysis

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

Python 3.9 or later is recommended.

### 2 — Train models from scratch (optional)

The pre-trained models are already provided in `models/`. To retrain from the raw corpora:

```bash
python src/01_preprocessing_and_training.py
```

This will clean both corpora and save new model files to `models/`.

> **Note:** Word2Vec training involves a stochastic initialisation step. Results will be numerically similar but not bit-for-bit identical to the provided models unless the same random seed and hardware configuration are used.

### 3 — Run the analysis

```bash
python src/02_analysis.py
```

All figures are saved to `outputs/figures/`. The script does **not** require an interactive display (`plt.show()` is not called); it writes PNG files directly to disk.

---

## Methods Summary

| Step | Method | Key Parameters |
|------|--------|----------------|
| Text cleaning | Lowercasing, digit removal, punctuation removal, stop-word removal, lemmatisation | NLTK English stop-words; WordNetLemmatizer |
| Word embedding | Word2Vec (skip-gram not specified; Gensim default is CBOW) | `vector_size=100`, `window=5`, `min_count=1`, `workers=4` |
| Dimensionality reduction | t-SNE | `n_components=2`, `perplexity=30`, `random_state=42` |
| Clustering | k-Means | `n_clusters=10`, `random_state=42` |
| Similarity network | Cosine similarity via Gensim `most_similar` | `topn=10` neighbours per central word |
| Visualisation | PCA (word vector comparison), scatter plots (clusters), NetworkX (similarity graphs) | `n_components=2`, `random_state=42` (PCA) |

For full variable and parameter definitions, see `CODEBOOK.md`.

---

## Dependencies

See `requirements.txt`. Key packages:

- `gensim` — Word2Vec model training and inference
- `nltk` — tokenisation, stop-word removal, lemmatisation
- `scikit-learn` — t-SNE, k-Means, PCA
- `matplotlib` — visualisation
- `networkx` — semantic similarity graph construction

---

## Citation

If you use this code or data, please cite:

```
[Author(s)], ([Year]). Rhetorical Shift in Trump Campaign Speeches (2016 vs. 2024):
A Word Embedding Analysis. [Journal/Conference]. [DOI]
```

---

## License

 CC BY 4.0
