"""Two-stage retrieval: cheap candidate generation, then a learned re-ranker.

THE IDEA
    Scoring every document with an expensive method is too slow, and a cheap method is not
    accurate enough at the very top. So search is done in two stages:

    Stage 1 (recall)     Fast rankers each propose their best candidates. The goal is only
                         that the right document is somewhere in the pool.
    Stage 2 (precision)  A slower, smarter scorer looks at each candidate in the pool and
                         puts the best one first.

    Here stage 1 is the union of the top 20 of BM25, TF-IDF and LSA, and stage 2 is a
    logistic regression over eight signals, trained on the dev incidents only.

WHY NOT JUST FUSE THE RANKERS
    Rank fusion treats every ranker as equally trustworthy. Experiment 1 shows that is
    false here (LSA is much weaker), so fusing by rank drags the result down. A learned
    re-ranker can weigh the signals instead, and can use signals no single ranker has,
    such as "same service" or "shares a rare identifier".

WHAT A PRODUCTION SYSTEM USES INSTEAD
    A cross-encoder: a transformer that reads the query and one candidate together and
    outputs a relevance score. The two-stage shape is the same; only the stage-2 scorer is
    stronger. embeddings.py has the interface for one, and experiment 13 runs it when the
    `fastembed` backend is used.

WHAT THE EXPERIMENT FOUND
    The re-ranker scores higher than TF-IDF alone, but not by more than chance explains on
    180 incidents (experiment 5), so it is not part of the default pipeline.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .retrieval import BM25Index, Hit, LsaIndex, TfidfIndex, incident_text, tokenize
from .routing import rare_identifiers

# The signals stage 2 sees for each (query, candidate) pair:
#   bm25, tfidf, lsa            the three raw scores (BM25 divided by the query's best BM25 score)
#   rank_bm25, rank_tfidf, ...  1 / rank in each ranker: 1.0 for the top result, 0.05 for the 20th
#   same_service                1 if the candidate happened on the same service
#   shared_identifiers          how many rare identifiers the two reports share
FEATURES = ("bm25", "tfidf", "lsa", "rank_bm25", "rank_tfidf", "rank_lsa", "same_service", "shared_identifiers")


class Reranker:
    def __init__(self, history: Sequence[dict], candidates_per_ranker: int = 20):
        self.history = list(history)
        texts = [incident_text(d) for d in self.history]
        self.rankers = {"bm25": BM25Index(texts), "tfidf": TfidfIndex(texts), "lsa": LsaIndex(texts)}
        self.token_sets = [set(tokenize(t)) for t in texts]
        self.pool = candidates_per_ranker
        self.model = None

    def candidates(self, incident: dict) -> tuple[list[int], np.ndarray]:
        """Candidate positions and their feature matrix (one row per candidate)."""
        query = incident_text(incident)
        scores = {name: ranker.scores(query) for name, ranker in self.rankers.items()}
        ranks = {}
        for name, s in scores.items():
            order = np.argsort(-s, kind="stable")
            ranks[name] = np.empty(len(s), dtype=int)
            ranks[name][order] = np.arange(1, len(s) + 1)
        # Stage 1: everything that any ranker puts in its top `pool`.
        pool = sorted({int(i) for r in ranks.values() for i in np.flatnonzero(r <= self.pool)})
        # BM25 scores have no fixed scale (they grow with query length), so they are divided
        # by the best score of this query. Cosine similarities are already between 0 and 1.
        top_bm25 = float(scores["bm25"].max()) or 1.0
        identifiers = rare_identifiers(query, self.rankers["bm25"])
        rows = [[scores["bm25"][i] / top_bm25, scores["tfidf"][i], scores["lsa"][i],
                 1.0 / ranks["bm25"][i], 1.0 / ranks["tfidf"][i], 1.0 / ranks["lsa"][i],
                 float(self.history[i]["service"] == incident["service"]),
                 float(len(identifiers & self.token_sets[i]))] for i in pool]
        return pool, np.array(rows)

    def fit(self, incidents: Sequence[dict]) -> "Reranker":
        """Train on labelled incidents: a candidate is positive if it has the same root cause.

        Every (incident, candidate) pair becomes one training row. The model learns which
        signals separate candidates with the right cause from the rest.
        """
        x, y = [], []
        for incident in incidents:
            pool, rows = self.candidates(incident)
            x.append(rows)
            y += [self.history[i]["root_cause"] == incident["labels"]["root_cause"] for i in pool]
        # StandardScaler puts every feature on the same scale, so the learned weights can be
        # compared with each other (see `weights`).
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self.model.fit(np.vstack(x), np.array(y))
        return self

    def weights(self) -> dict[str, float]:
        """Standardised coefficient of every feature (larger = more influence).

        Rounded: the last digits of a fitted coefficient vary from run to run."""
        return dict(zip(FEATURES, (round(float(c), 4) for c in self.model[-1].coef_[0])))

    def search(self, incident: dict, top_k: int = 10) -> list[Hit]:
        if self.model is None:
            raise RuntimeError("call fit() before search()")
        pool, rows = self.candidates(incident)
        # Stage 2: the model's probability that a candidate has the same root cause is its score.
        probability = self.model.predict_proba(rows)[:, 1]
        order = np.argsort(-probability, kind="stable")[:top_k]
        return [Hit(self.history[pool[j]], float(probability[j]), rank) for rank, j in enumerate(order, start=1)]

    def pool_recall(self, incident: dict) -> bool:
        """Is there at least one correct candidate in the pool? (the ceiling for stage 2)

        Stage 2 can only reorder what stage 1 found. If the right document is not in the
        pool, no re-ranker can rescue the query, so this number is always reported.
        """
        pool, _ = self.candidates(incident)
        return any(self.history[i]["root_cause"] == incident["labels"]["root_cause"] for i in pool)
