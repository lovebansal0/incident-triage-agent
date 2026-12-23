"""Two places to keep knowledge: in an index, or in a model's weights.

THE QUESTION BEHIND "RAG OR FINE-TUNING?"
    A system can know things in two ways.

    * In an index (retrieval, the R of RAG). Knowledge is stored as documents. To teach the
      system something new you add a document; nothing is trained. Every answer can point
      at the documents it came from.
    * In weights (training, which is what fine-tuning does to a language model). Knowledge
      is compressed into the numbers of a model. To teach it something new you train again.
      Answers come without a source.

    This file makes that trade-off measurable at small scale. The "model with knowledge in
    its weights" is a text classifier (TF-IDF features, logistic regression) trained to
    predict the root cause of an incident. It stands in for a fine-tuned model in exactly
    one respect: what it knows changes only when it is retrained. It is NOT a fine-tuned
    language model, and nothing here measures language-model fine-tuning.

WHAT "WRITE-BACK" MEANS
    When an incident is resolved, its report and its confirmed root cause are added to the
    index. That is the system's long-term memory: the next similar incident finds it. With
    retrieval, write-back is one append. With a trained model it is a new training run.

Experiment 12 measures three things: both approaches on the same knowledge, both after 180
newly resolved incidents arrive, and both when a kind of incident appears that neither has
ever seen.
"""
from __future__ import annotations

import inspect
from typing import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .retrieval import Retriever, incident_text, tokenize
from .routing import predict_root_cause


def as_resolved(incident: dict) -> dict:
    """A test incident after it has been resolved: its labels become part of the record,
    in the same shape as a past incident, so it can be written back to the index."""
    return {**{k: v for k, v in incident.items() if k != "labels"},
            "root_cause": incident["labels"]["root_cause"], "owner_team": incident["labels"]["owner_team"]}


def _logistic_regression(freedom: float) -> LogisticRegression:
    """A logistic regression whose weights may grow more the larger `freedom` is.

    scikit-learn calls this setting C up to version 1.9 and alpha = 1 / C from 1.10 on.
    Both spellings give the same model; this picks the one the installed version expects.
    """
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / freedom, max_iter=2000)
    return LogisticRegression(C=freedom, max_iter=2000)


class CauseClassifier:
    """Knowledge in weights: predicts the root cause directly from the text.

    `regularisation` is the classic C of logistic regression: larger values let the model
    fit the training incidents more closely. Experiment 12 picks it on the dev split.
    """

    def __init__(self, incidents: Sequence[dict], regularisation: float = 10.0):
        self.model = make_pipeline(TfidfVectorizer(analyzer=tokenize, sublinear_tf=True),
                                   _logistic_regression(regularisation))
        self.model.fit([incident_text(i) for i in incidents], [i["root_cause"] for i in incidents])

    @property
    def known_causes(self) -> set[str]:
        """A classifier can only ever answer with a label it was trained on."""
        return set(self.model[-1].classes_)

    def predict_many(self, incidents: Sequence[dict]) -> list[str]:
        return [str(label) for label in self.model.predict([incident_text(i) for i in incidents])]

    def predict(self, incident: dict) -> str:
        return self.predict_many([incident])[0]


class RetrievalMemory:
    """Knowledge in an index: predicts the root cause by a vote among the nearest documents.

    `write_back` is the whole learning procedure: append the resolved incidents and rebuild
    the index (at this size a rebuild takes milliseconds; a real store appends in place).
    """

    def __init__(self, incidents: Sequence[dict], method: str = "tfidf"):
        self.method = method
        self.docs = list(incidents)
        self.retriever = Retriever(self.docs, incident_text, method)

    def write_back(self, resolved: Sequence[dict]) -> "RetrievalMemory":
        return RetrievalMemory(self.docs + list(resolved), self.method)

    def predict(self, incident: dict, k: int = 5) -> str | None:
        return predict_root_cause(self.retriever.search(incident_text(incident), k), k)

    def predict_many(self, incidents: Sequence[dict], k: int = 5) -> list[str | None]:
        return [self.predict(incident, k) for incident in incidents]
