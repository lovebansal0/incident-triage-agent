"""A tiny inverted-file (IVF) vector index, to make one vector-database trade-off measurable.

THE PROBLEM A VECTOR INDEX SOLVES
    Exact search compares the query vector with every stored vector. That is fine for a
    few thousand vectors and hopeless for a hundred million. A vector database therefore
    builds an index that lets it look at only a small part of the collection. Such search
    is called approximate nearest-neighbour (ANN) search: it is fast because it accepts
    that it will sometimes miss a true neighbour.

HOW AN IVF INDEX WORKS
    Build:   cluster all vectors once with k-means into `nlist` groups, and remember each
             group's centre (centroid) and members.
    Search:  compare the query with the `nlist` centroids only, pick the `nprobe` nearest
             groups, and search exactly inside those.

    With nprobe = 1 of 16 groups the search looks at about one sixteenth of the vectors.
    A true neighbour that sits just across a cluster boundary is never looked at, and
    nothing in the result says so. Raising `nprobe` buys the lost recall back with time.
    Other index types (HNSW graphs, for example) are built differently but expose the same
    trade-off through a setting of their own.

WHAT TO MEASURE
    Recall against exact search: of the true top 5, how many did the index return?
    Experiment 7 reports it for each `nprobe`, on LSA vectors and (experiment 13) on
    pre-trained embeddings.

The corpus here is far too small to need this; the point is the recall behaviour.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


class IVFIndex:
    def __init__(self, vectors: np.ndarray, nlist: int = 16, seed: int = 0):
        """`vectors` are unit-length rows, so a dot product is the cosine similarity."""
        self.vectors = vectors
        self.nlist = min(nlist, len(vectors))
        kmeans = KMeans(n_clusters=self.nlist, n_init=10, random_state=seed).fit(vectors)
        # Centroids are averages, so they are shorter than length 1. Normalising them makes
        # "nearest centroid by dot product" mean "nearest by angle", like everything else here.
        norms = np.linalg.norm(kmeans.cluster_centers_, axis=1, keepdims=True)
        self.centroids = kmeans.cluster_centers_ / np.where(norms == 0, 1.0, norms)
        # The "inverted file": for each cluster, the positions of the vectors assigned to it.
        self.lists = [np.flatnonzero(kmeans.labels_ == c) for c in range(self.nlist)]

    def search(self, query: np.ndarray, top_k: int = 5, nprobe: int = 1) -> tuple[list[int], int]:
        """Return (positions of the best matches, number of vectors actually compared)."""
        # Step 1: which clusters are worth opening? Only `nlist` comparisons.
        probe = np.argsort(-(self.centroids @ query), kind="stable")[:max(1, min(nprobe, self.nlist))]
        candidates = np.concatenate([self.lists[c] for c in probe])
        if not len(candidates):
            return [], 0
        # Step 2: exact search, but only among the members of those clusters.
        scores = self.vectors[candidates] @ query
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [int(candidates[i]) for i in order], int(len(candidates))


def exact_search(vectors: np.ndarray, query: np.ndarray, top_k: int = 5) -> list[int]:
    """The ground truth an approximate index is measured against: compare with everything."""
    return [int(i) for i in np.argsort(-(vectors @ query), kind="stable")[:top_k]]
