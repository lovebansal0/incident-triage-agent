"""Retrieval over incidents and troubleshooting guides.

WHAT RETRIEVAL IS
    Given a query (here: the text of a new incident) and a collection of documents (past
    incidents, guides), give every document a score and return the best few. Everything
    else in this repository, from the root-cause vote to the agent's tools, starts from that
    ranked list. This is the "R" of retrieval-augmented generation (RAG).

THE TWO FAMILIES
    Lexical ("sparse")   Score by shared words. BM25 and TF-IDF are lexical. Strong when the
                         exact words matter (an identifier, an error code) and blind to
                         meaning: "sign in" and "log in" share only one word.
    Dense ("semantic")   Turn every text into a short vector of numbers and score by the
                         angle between vectors. Texts that mean similar things can match
                         without sharing words. LSA below is the simplest dense method; the
                         pre-trained models in embeddings.py are the modern ones.

THE INDEXES IN THIS FILE, all behind the same two methods (`scores`, `search`)
    BM25Index   lexical ranking, written out in full below.
    TfidfIndex  TF-IDF vectors with cosine similarity.
    LsaIndex    TF-IDF reduced with truncated SVD (latent semantic analysis): a small local
                stand-in for dense embeddings that needs no model download and no API key.
    RankFusion  reciprocal rank fusion (RRF) of any rankers; HybridIndex is BM25 + LSA.

Which one is best is not assumed anywhere: experiment 1 measures all of them, and the
default is whatever won on the dev split.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

# Identifiers such as et-3/14/3, build-2026.4.1 and atlas-policy-v7.json stay one token,
# because an exact artifact match is the strongest signal that an incident is a recurrence.
# A tokenizer that split on every punctuation mark would turn "kid-3800" into "kid" and
# "3800", and both pieces would match many unrelated incidents.
_TOKEN = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")
# Words so common that they say nothing about the topic. Dropping them keeps scores about content.
STOPWORDS = frozenset(
    "a an the and or of in on for to is are was were be been with at by from that this it as "
    "not no we our has have had".split())


def tokenize(text: str) -> list[str]:
    """Lower-case the text and cut it into tokens (words and whole identifiers)."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def _unit_rows(x: np.ndarray) -> np.ndarray:
    """Scale every row to length 1. For unit vectors the dot product IS the cosine
    similarity, so one matrix multiplication scores a query against every document."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


class _Index:
    """Shared ranking logic. Subclasses provide `n` and `scores(query)`."""
    name = "index"
    n = 0

    def scores(self, query: str) -> np.ndarray:  # pragma: no cover - interface
        """One score per document, in corpus order. Higher means more relevant."""
        raise NotImplementedError

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """Return [(document position, score)], best first. Ties keep corpus order."""
        s = self.scores(query)
        # A stable sort makes the result deterministic: two documents with the same score
        # always come out in the same order, so every run of an experiment agrees.
        order = np.argsort(-s, kind="stable")[:top_k]
        return [(int(i), float(s[i])) for i in order]


class BM25Index(_Index):
    """BM25, the standard lexical ranking function of search engines.

    For every query word that a document contains, the document earns

        idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average_length))

    * idf (inverse document frequency) makes rare words count more: a word found in 3 of
      480 incidents says far more than a word found in 300 of them.
    * tf is how often the word occurs in the document. The formula saturates: the fifth
      occurrence adds much less than the first. `k1` sets how fast.
    * The last part normalises for length, so a long document does not win just by
      containing more words. `b` sets how strongly (0 = not at all, 1 = fully).

    It is implemented here instead of imported so that document frequencies are available
    to the recurrence rule in routing.py, and so that every term of the formula is visible.
    """
    name = "bm25"

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        docs = [tokenize(t) for t in texts]
        self.n = len(docs)
        self.k1, self.b = k1, b
        self.doc_len = np.array([len(d) for d in docs], dtype=float)
        self.avg_len = float(self.doc_len.mean()) if self.n else 0.0
        # The inverted index: for each word, the documents that contain it and how often.
        # Scoring a query only touches the documents that share a word with it.
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.postings.setdefault(term, []).append((i, tf))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n)
        for term in set(tokenize(query)):               # each query term counts once
            for i, tf in self.postings.get(term, ()):
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                s[i] += self.idf[term] * tf * (self.k1 + 1) / norm
        return s

    def doc_freq(self, term: str) -> int:
        """In how many documents the term occurs. Used to decide whether an identifier is rare."""
        return len(self.postings.get(term, ()))


class TfidfIndex(_Index):
    """TF-IDF vectors compared by cosine similarity.

    Every document becomes a long, mostly empty vector with one position per word of the
    vocabulary. The value at a position is high when the word is frequent in the document
    (tf) and rare in the collection (idf). The query is turned into a vector the same way,
    and the score is the cosine of the angle between the two.

    The difference from BM25 is the normalisation: here the whole vector is scaled to
    length 1, and the query's own word weights count too.
    """
    name = "tfidf"

    def __init__(self, texts: Sequence[str]):
        self.n = len(texts)
        # sublinear_tf uses 1 + log(tf): a word repeated ten times is not ten times as important.
        self.vectorizer = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(texts)          # rows are L2-normalised

    def scores(self, query: str) -> np.ndarray:
        # Sparse matrix times sparse vector: cosine similarity with every document at once.
        return (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()


class LsaIndex(_Index):
    """Latent semantic analysis: TF-IDF vectors squeezed into a few dense dimensions.

    Truncated SVD finds the `dim` directions that explain most of the variation in the
    TF-IDF matrix. Words that tend to occur in the same documents end up pointing the same
    way, so two texts can be close without sharing a word. That is the idea behind every
    embedding model; LSA is the version that needs nothing but the corpus itself.

    Its weakness is the same as its strength: 64 numbers cannot keep apart thousands of
    distinct identifiers, so exact matches get blurred (experiments 1 and 4).
    """
    name = "lsa"

    def __init__(self, texts: Sequence[str], dim: int = 64, seed: int = 0):
        self.n = len(texts)
        self.vectorizer = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
        x = self.vectorizer.fit_transform(texts)
        # SVD cannot produce more dimensions than there are documents or words.
        self.dim = max(1, min(dim, x.shape[0] - 1, x.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=self.dim, random_state=seed)      # seeded: same vectors every run
        self.docs = _unit_rows(self.svd.fit_transform(x))

    def embed(self, query: str) -> np.ndarray:
        """Unit vector of a query in the same space as the documents."""
        return _unit_rows(self.svd.transform(self.vectorizer.transform([query])))[0]

    def scores(self, query: str) -> np.ndarray:
        return self.docs @ self.embed(query)


class RankFusion(_Index):
    """Reciprocal rank fusion (RRF) of any number of rankers over the same documents.

    score(d) = sum over rankers of 1 / (rrf_k + rank of d in that ranker)

    Only ranks are used, never raw scores, so rankers whose scores live on different scales
    (BM25 sums, cosine similarities) can be combined without normalising anything. Every
    ranker gets the same vote; experiment 1 shows what that costs when one of them is weak.
    `rrf_k` damps the difference between rank 1 and rank 2; 60 is the customary value.
    """
    name = "fusion"

    def __init__(self, parts: Sequence[_Index], rrf_k: int = 60):
        self.parts: list[_Index] = list(parts)
        self.n = self.parts[0].n
        self.rrf_k = rrf_k

    def scores(self, query: str) -> np.ndarray:
        fused = np.zeros(self.n)
        for part in self.parts:
            order = np.argsort(-part.scores(query), kind="stable")
            ranks = np.empty(self.n, dtype=int)
            ranks[order] = np.arange(1, self.n + 1)          # ranks[i] = position of document i, best = 1
            fused += 1.0 / (self.rrf_k + ranks)
        return fused


class HybridIndex(RankFusion):
    """The default hybrid: rank fusion of BM25 (lexical) and LSA (latent semantic)."""
    name = "hybrid"

    def __init__(self, texts: Sequence[str], rrf_k: int = 60, dim: int = 64):
        super().__init__([BM25Index(texts), LsaIndex(texts, dim=dim)], rrf_k)


METHODS: dict[str, Callable[[Sequence[str]], _Index]] = {
    "bm25": BM25Index, "tfidf": TfidfIndex, "lsa": LsaIndex, "hybrid": HybridIndex}


def incident_text(incident: dict, fields: Sequence[str] = ("title", "summary", "logs")) -> str:
    """Text of an incident used for indexing and querying. Labels are never included.

    This one function decides what retrieval and the models can see. Root cause, owner and
    the "repeats incident X" label live under other keys and are never read here, which is
    what keeps the evaluation honest. `fields` is what experiment 2 varies.
    """
    parts = []
    for name in fields:
        value = incident.get(name, "")
        parts.append(" ".join(value) if isinstance(value, list) else str(value))
    return " ".join(parts)


def tsg_text(tsg: dict) -> str:
    """Text of a troubleshooting guide: title and all four sections."""
    return " ".join([tsg["title"], *tsg["symptoms"], *tsg["diagnosis"], *tsg["mitigation"], *tsg["questions"]])


@dataclass
class Hit:
    """One search result: the document, its score, and its rank (1 = best)."""
    doc: dict
    score: float
    rank: int


class Retriever:
    """An index plus the documents it ranks."""

    def __init__(self, docs: Sequence[dict], to_text: Callable[[dict], str], method: str = "hybrid",
                 index: _Index | None = None):
        """Build the index named by `method`, or wrap an index that was built elsewhere
        (`index=`), for example a DenseIndex over embeddings from triage/embeddings.py."""
        self.docs = list(docs)
        if index is not None:
            self.method, self.index = index.name, index
            return
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose from {sorted(METHODS)}")
        self.method = method
        self.index = METHODS[method]([to_text(d) for d in self.docs])

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        return [Hit(self.docs[i], score, rank)
                for rank, (i, score) in enumerate(self.index.search(query, top_k), start=1)]
