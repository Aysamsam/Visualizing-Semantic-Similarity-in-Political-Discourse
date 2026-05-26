# CODEBOOK — Variable Definitions, Coding Scheme, and Transformations

## 1. Raw Corpora

### Source Files

| Variable | Description |
|----------|-------------|
| `Donald-Trump_2016.txt` | Plain-text corpus of Trump's campaign speeches, 2016 election cycle |
| `Donald-Trump_2024.txt` | Plain-text corpus of Trump's campaign speeches, 2024 election cycle |

### Encoding & Format

- Character encoding: UTF-8 (with BOM on the 2016 file; handled via `utf-8-sig` or by stripping the BOM)
- Line endings: CRLF (`\r\n`) — normalised to LF during loading via `str.strip()`
- Unit of analysis: one line per document instance fed to the Word2Vec training pipeline

---

## 2. Text Cleaning Pipeline (`clean_text` function)

The following transformations are applied **in order** to every line of the corpus before model training:

| Step | Operation | Tool / Method | Rationale |
|------|-----------|---------------|-----------|
| 1 | Convert to lowercase | `str.lower()` | Ensures case-insensitive matching (e.g. "America" = "america") |
| 2 | Remove digits | `re.sub(r'\d+', '', text)` | Numerical tokens (years, statistics) are not semantically stable across corpora and add noise |
| 3 | Remove punctuation | `str.translate(str.maketrans('', '', string.punctuation))` | Strips all ASCII punctuation; note that Unicode punctuation (e.g. `'`, `–`, `—`) is **not** removed by this step and may persist in tokens |
| 4 | Tokenise | `nltk.word_tokenize()` | Splits on whitespace and punctuation boundaries using the NLTK Punkt tokeniser |
| 5 | Remove stop-words | NLTK `stopwords.words('english')` (179 words) | Removes high-frequency function words that carry little semantic signal |
| 6 | Lemmatise | `nltk.stem.WordNetLemmatizer.lemmatize()` | Reduces inflected forms to their dictionary base form (e.g. "countries" → "country") using WordNet; default POS tag is noun |

### Output

The function returns a **list of tokens** (Python `list[str]`) for each input line. The corpus is represented as a `list[list[str]]` — a list of tokenised documents.

### Known Limitations

- Unicode punctuation (`'`, `–`, `—`) is **not** removed by Step 3 (only ASCII punctuation is covered by `string.punctuation`). These characters may appear as standalone tokens.
- The lemmatiser uses only the default `noun` POS tag. Verbs are not lemmatised to their root (e.g. "going" → "going", not "go"). A full POS-aware pipeline would improve lemmatisation quality.
- Stop-word removal uses NLTK's fixed English list. Campaign-specific high-frequency words (e.g. "going", "great") are retained and appear prominently in clusters.

---

## 3. Word2Vec Model Parameters

Both models are trained with the **same hyperparameters** to ensure comparability:

| Parameter | Value | Definition |
|-----------|-------|------------|
| `vector_size` | 100 | Dimensionality of the word embedding vectors |
| `window` | 5 | Maximum distance (in tokens) between a target word and its context words |
| `min_count` | 1 | Minimum frequency threshold; words appearing fewer times than this are excluded. Set to 1 to retain the full vocabulary |
| `workers` | 4 | Number of parallel CPU threads used during training |
| `epochs` | 5 | Number of full passes over the training corpus (Gensim default) |
| `sg` | 0 (default) | Training algorithm: 0 = CBOW (Continuous Bag of Words), 1 = Skip-gram |
| `hs` | 0 (default) | Output layer: 0 = negative sampling |
| `negative` | 5 (default) | Number of noise words sampled per positive example under negative sampling |
| `alpha` | 0.025 (default) | Initial learning rate |
| `random seed` | Not fixed during training | Training is **stochastic**; results are numerically reproducible only under identical hardware and thread configuration |

### Output Vocabulary

| Model | Vocabulary size | Vector matrix shape |
|-------|----------------|---------------------|
| 2016 | 5,190 words | (5190, 100) |
| 2024 | 7,510 words | (7510, 100) |

Vocabulary size difference reflects the larger and more lexically diverse 2024 corpus.

---

## 4. t-SNE Dimensionality Reduction

Applied to the full vocabulary embedding matrix of each model separately.

| Parameter | Value | Definition |
|-----------|-------|------------|
| `n_components` | 2 | Number of output dimensions (for 2D scatter visualisation) |
| `perplexity` | 30 | Balances local vs. global structure; roughly equivalent to the effective number of neighbours considered |
| `random_state` | 42 | Fixes the random seed for reproducibility |

**Input:** NumPy array of shape `(vocab_size, 100)` — one row per word in the vocabulary  
**Output:** NumPy array of shape `(vocab_size, 2)` — 2D coordinates for each word

> t-SNE is a non-linear, non-deterministic algorithm (beyond the fixed `random_state`). The 2D layout is suitable for visualisation but distances between clusters are **not** directly interpretable as semantic distances.

---

## 5. k-Means Clustering

Applied to the 2D t-SNE output of each model separately.

| Parameter | Value | Definition |
|-----------|-------|------------|
| `n_clusters` | 10 | Number of clusters (themes) to identify per model |
| `random_state` | 42 | Fixes centroid initialisation for reproducibility |

**Input:** NumPy array of shape `(vocab_size, 2)` — t-SNE reduced coordinates  
**Output:** Integer cluster label array of shape `(vocab_size,)`, values in range [0, 9]

**Cluster-to-word mapping:** Each word is assigned to one cluster. Clusters are presented by listing the first 10 words (in vocabulary-index order, not by frequency or centrality).

---

## 6. Semantic Similarity Analysis

Computed using Gensim's `KeyedVectors.most_similar()`, which returns the `topn` words with the highest **cosine similarity** to a query word in the embedding space.

| Parameter | Value | Definition |
|-----------|-------|------------|
| `topn` | 10 | Number of nearest neighbours returned per query word |

**Similarity metric:** Cosine similarity between L2-normalised word vectors (range: −1 to 1; higher = more similar)

### Central Words Analysed

The following 33 words were selected as central nodes for the semantic similarity network, chosen to span political, economic, and geopolitical themes present across both campaigns:

```
'people', 'great', 'support', 'fight', 'america', 'change', 'strong', 'stop',
'oil', 'energy', 'smart', 'build', 'challenge', 'proud', 'freedom', 'action',
'wealthy', 'mistake', 'global', 'elected', 'control', 'policy', 'international',
'border', 'iran', 'israel', 'russia', 'china', 'syria', 'iraq', 'victory',
'truth', 'business'
```

---

## 7. PCA Word Vector Comparison

Applied to a user-specified subset of words for cross-model comparison.

| Parameter | Value | Definition |
|-----------|-------|------------|
| `n_components` | 2 | Output dimensions |

**Procedure:**
1. Word vectors for the target words are extracted from each model.
2. The two sets of vectors are concatenated (2016 vectors first, then 2024).
3. PCA is fit on the combined matrix and both sets are projected into the same 2D space.
4. Words from each model are plotted in different colours to allow visual comparison of relative positions.

> **Caveat:** Because each Word2Vec model is trained independently, the embedding spaces are **not aligned**. PCA of concatenated vectors provides a rough visual comparison but geometric distances between the two colour groups (2016 blue vs. 2024 red) do not directly reflect semantic change. Proper cross-model comparison requires Procrustes alignment or similar techniques.

---

## 8. Figures Generated

| Filename | Description |
|----------|-------------|
| `outputs/figures/clusters_2016.png` | t-SNE scatter plot of 2016 vocabulary, coloured by k-Means cluster label |
| `outputs/figures/clusters_2024.png` | t-SNE scatter plot of 2024 vocabulary, coloured by k-Means cluster label |
| `outputs/figures/word_vectors_pca.png` | PCA projection of selected word vectors from both models |
| `outputs/figures/similarity_network_2016.png` | Semantic similarity network for 2016 model |
| `outputs/figures/similarity_network_2024.png` | Semantic similarity network for 2024 model |

---

## 9. NLTK Resources Used

| Resource | Version tag | Purpose |
|----------|-------------|---------|
| `punkt` | Current | Word tokenisation |
| `punkt_tab` | Current | Tokenisation (Gensim compatibility) |
| `wordnet` | Current | Lemmatisation |
| `stopwords` | Current | Stop-word list (English) |
| `omw-1.4` | Current | Open Multilingual Wordnet (supports WordNetLemmatizer) |
