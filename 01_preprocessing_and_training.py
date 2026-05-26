"""
01_preprocessing_and_training.py
=================================
Text cleaning pipeline and Word2Vec model training.

This script:
  1. Loads the raw speech corpora for 2016 and 2024.
  2. Applies a reproducible text-cleaning pipeline (lowercasing, digit removal,
     punctuation removal, stop-word removal, lemmatisation).
  3. Trains a separate Word2Vec model on each cleaned corpus.
  4. Saves the trained models to the ``models/`` directory.

Usage
-----
    python src/01_preprocessing_and_training.py

The pre-trained models are already provided in ``models/``.  Re-running this
script will overwrite them.  See README.md and CODEBOOK.md for full
documentation of cleaning steps and model hyperparameters.

Dependencies
------------
    gensim, nltk
    (see requirements.txt for versions)
"""

import os
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from gensim.models import Word2Vec


# ---------------------------------------------------------------------------
# Configuration — edit these paths/parameters if needed
# ---------------------------------------------------------------------------

DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

CORPUS_FILES = {
    "2016": os.path.join(DATA_DIR, "Donald-Trump_2016.txt"),
    "2024": os.path.join(DATA_DIR, "Donald-Trump_2024.txt"),
}

MODEL_SAVE_PATHS = {
    "2016": os.path.join(MODELS_DIR, "word2vec_model1_2016.model"),
    "2024": os.path.join(MODELS_DIR, "word2vec_model_2024.model"),
}

# Word2Vec hyperparameters (see CODEBOOK.md §3 for full definitions)
W2V_PARAMS = {
    "vector_size": 100,   # Dimensionality of word embedding vectors
    "window":      5,     # Context window size (tokens)
    "min_count":   1,     # Minimum token frequency to include in vocabulary
    "workers":     4,     # Parallel training threads
    "epochs":      5,     # Training passes over the corpus
}


# ---------------------------------------------------------------------------
# NLTK resource downloads
# ---------------------------------------------------------------------------

def download_nltk_resources() -> None:
    """Download the specific NLTK resources required by this script.

    Only the packages actually used are downloaded (not the full ``all``
    bundle, which is several gigabytes and unnecessary here).
    """
    required = ["punkt", "punkt_tab", "wordnet", "stopwords", "omw-1.4"]
    for resource in required:
        nltk.download(resource, quiet=True)


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> list[str]:
    """Clean a single text string and return a list of tokens.

    Transformations applied in order:
        1. Lowercase
        2. Remove digits
        3. Remove ASCII punctuation
        4. Tokenise (NLTK Punkt)
        5. Remove English stop-words
        6. Lemmatise (WordNet, default POS = noun)

    Parameters
    ----------
    text : str
        A single raw text string (e.g. one line from the corpus).

    Returns
    -------
    list[str]
        Cleaned, lemmatised tokens.  Empty strings are excluded.

    Notes
    -----
    Unicode punctuation (``'``, ``–``, ``—``) is NOT removed by step 3
    because ``string.punctuation`` covers only ASCII.  These characters
    may appear as standalone tokens.  See CODEBOOK.md §2 for details.
    """
    # Step 1 — Lowercase
    text = text.lower()

    # Step 2 — Remove digits
    text = re.sub(r"\d+", "", text)

    # Step 3 — Remove ASCII punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Step 4 — Tokenise
    tokens = nltk.word_tokenize(text)

    # Step 5 — Remove stop-words
    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words]

    # Step 6 — Lemmatise (noun POS by default)
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word.strip()]

    return tokens


def load_and_clean_corpus(filepath: str) -> list[list[str]]:
    """Load a plain-text corpus file and apply ``clean_text`` to each line.

    Tries UTF-8 first; falls back to ISO-8859-1 if a decode error occurs.

    Parameters
    ----------
    filepath : str
        Absolute or relative path to the corpus ``.txt`` file.

    Returns
    -------
    list[list[str]]
        A list of token lists — one inner list per non-empty line.
    """
    encodings = ["utf-8-sig", "utf-8", "ISO-8859-1"]
    lines = None

    for enc in encodings:
        try:
            with open(filepath, "r", encoding=enc) as fh:
                lines = fh.readlines()
            print(f"  Loaded '{os.path.basename(filepath)}' with encoding '{enc}'.")
            break
        except (UnicodeDecodeError, FileNotFoundError) as exc:
            if isinstance(exc, FileNotFoundError):
                raise
            print(f"  Encoding '{enc}' failed, trying next...")

    if lines is None:
        raise RuntimeError(f"Could not decode '{filepath}' with any attempted encoding.")

    cleaned = [clean_text(line) for line in lines]
    # Filter out empty documents (blank lines produce empty token lists)
    cleaned = [doc for doc in cleaned if doc]
    return cleaned


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train_word2vec(corpus: list[list[str]], **kwargs) -> Word2Vec:
    """Train a Word2Vec model on a tokenised corpus.

    Parameters
    ----------
    corpus : list[list[str]]
        Tokenised corpus — a list of token lists.
    **kwargs
        Passed directly to ``gensim.models.Word2Vec``.

    Returns
    -------
    gensim.models.Word2Vec
        Trained model.
    """
    model = Word2Vec(sentences=corpus, **kwargs)
    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full preprocessing and training pipeline for both years."""

    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Downloading NLTK resources...")
    download_nltk_resources()

    for year, corpus_path in CORPUS_FILES.items():
        print(f"\n{'=' * 60}")
        print(f"Processing {year} corpus: {corpus_path}")
        print(f"{'=' * 60}")

        # --- Load and clean ---
        print("  Cleaning corpus...")
        cleaned_corpus = load_and_clean_corpus(corpus_path)
        total_tokens = sum(len(doc) for doc in cleaned_corpus)
        print(f"  Documents (non-empty lines): {len(cleaned_corpus):,}")
        print(f"  Total tokens after cleaning: {total_tokens:,}")

        # --- Train ---
        print(f"  Training Word2Vec model (params: {W2V_PARAMS})...")
        model = train_word2vec(cleaned_corpus, **W2V_PARAMS)
        vocab_size = len(model.wv.key_to_index)
        print(f"  Vocabulary size: {vocab_size:,}")

        # --- Save ---
        save_path = MODEL_SAVE_PATHS[year]
        model.save(save_path)
        print(f"  Model saved to: {save_path}")

        # --- Sanity check ---
        sample_words = list(model.wv.key_to_index.keys())[:5]
        print(f"  Sample vocabulary entries: {sample_words}")

    print("\nAll models trained and saved successfully.")


if __name__ == "__main__":
    main()
