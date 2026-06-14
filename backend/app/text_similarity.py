"""
PharmaSense Agent — Lightweight Text Similarity
==================================================
A small, dependency-free TF-IDF + cosine similarity implementation.

We deliberately avoid scikit-learn here: it requires a compiled C
extension and on some Windows/Python version combinations pip has no
prebuilt wheel available, forcing a from-source build that needs a C
compiler. For a hackathon MVP that needs to install instantly on any
judge's machine, a ~60-line pure-Python implementation is more reliable
than a heavy ML dependency we only use for cosine similarity.
"""

import math
import re
from collections import Counter
from typing import List, Dict

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small stopword list — enough to stop common words from dominating
# similarity scores. Not exhaustive on purpose.
_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on",
    "for", "with", "as", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "at", "by", "from",
    "has", "have", "had", "not", "no", "than", "then", "so", "such",
    "may", "often", "more", "less", "may", "which", "who", "into", "over",
    "after", "before", "between", "within", "their", "may", "often",
}


def tokenize(text: str) -> List[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def _term_frequencies(tokens: List[str]) -> Dict[str, float]:
    if not tokens:
        return {}
    counts = Counter(tokens)
    total = len(tokens)
    return {term: count / total for term, count in counts.items()}


def compute_tfidf_vectors(documents: List[str]) -> List[Dict[str, float]]:
    """
    Computes TF-IDF vectors for a list of documents.
    Returns a list (same order as input) of {term: tfidf_weight} dicts.
    """
    tokenized = [tokenize(doc) for doc in documents]
    n_docs = len(tokenized)

    # Document frequency: how many docs contain each term
    df = Counter()
    for tokens in tokenized:
        for term in set(tokens):
            df[term] += 1

    idf = {
        term: math.log((1 + n_docs) / (1 + freq)) + 1.0
        for term, freq in df.items()
    }

    vectors = []
    for tokens in tokenized:
        tf = _term_frequencies(tokens)
        vec = {term: weight * idf.get(term, 0.0) for term, weight in tf.items()}
        vectors.append(vec)

    return vectors


def cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0

    common_terms = set(vec_a.keys()) & set(vec_b.keys())
    dot = sum(vec_a[t] * vec_b[t] for t in common_terms)

    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)
