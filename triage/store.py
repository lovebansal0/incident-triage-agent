"""Loads the dataset and builds the retrievers the rest of the code uses.

A KnowledgeBase is what a vector database plus a document store would be in a larger
system: the documents, the indexes over them, and lookups by id. Everything else (the
deterministic pipeline, the agent's tools, the experiments) asks this one object.

It is also where data visibility is enforced. `for_user` returns a second KnowledgeBase
that was built from only the documents a user may see. Nothing downstream needs to know
about permissions: it simply cannot find what is not in its index.
"""
from __future__ import annotations

import json
from pathlib import Path

from .retrieval import BM25Index, Retriever, incident_text, tsg_text

# Defaults are the choices experiment 1 makes on the dev split (see results/results.json);
# tests/test_experiments.py fails if the two ever disagree.
DEFAULT_INCIDENT_METHOD = "tfidf"
DEFAULT_GUIDE_METHOD = "hybrid"


def read_jsonl(path: str | Path) -> list[dict]:
    """JSON Lines: one JSON object per line. Easy to diff, easy to append to."""
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class KnowledgeBase:
    """Past incidents, troubleshooting guides and the held-out test incidents."""

    def __init__(self, data_dir: str | Path = "data", incident_method: str = DEFAULT_INCIDENT_METHOD,
                 guide_method: str = DEFAULT_GUIDE_METHOD, *, records: tuple[list, list, list] | None = None):
        if records is None:
            root = Path(data_dir)
            if not (root / "incidents_history.jsonl").exists():
                raise FileNotFoundError(f"No dataset in {root}/. Run: python -m triage.cli gen-data")
            records = (read_jsonl(root / "incidents_history.jsonl"), read_jsonl(root / "tsgs.jsonl"),
                       read_jsonl(root / "incidents_test.jsonl"))
        self.history, self.tsgs, self.test = records
        self.partial = False       # True for a view from which restricted documents were removed
        self.incident_method, self.guide_method = incident_method, guide_method
        # Two corpora, two indexes: "what happened before" and "what to do about it".
        self.incidents = Retriever(self.history, incident_text, incident_method)
        self.guides = Retriever(self.tsgs, tsg_text, guide_method)
        # Lexical index kept separately: document frequencies drive the recurrence rule.
        self.lexical = BM25Index([incident_text(i) for i in self.history])
        self._test_by_id = {i["id"]: i for i in self.test}
        self._history_by_id = {i["id"]: i for i in self.history}
        self._tsg_by_id = {t["id"]: t for t in self.tsgs}

    def for_user(self, user) -> "KnowledgeBase":
        """A view containing only what this user may see. Indexes are rebuilt from the
        visible documents, so restricted ones cannot influence or appear in any result.

        This is "filter before ranking" (also called pre-filtering or security trimming).
        The alternative, ranking over everything and dropping forbidden results afterwards,
        is easier to build and is measured against this in experiment 9.

        Rebuilding indexes per user is fine for 480 documents. A real system keeps one
        index and filters inside it by a metadata field, or keeps one partition per group.
        """
        from .access import can_see

        history = [d for d in self.history if can_see(user, d)]
        guides = [g for g in self.tsgs if can_see(user, g)]
        if len(history) == len(self.history) and len(guides) == len(self.tsgs):
            return self            # nothing is hidden from this user: no need for a second copy
        view = KnowledgeBase(incident_method=self.incident_method, guide_method=self.guide_method,
                             records=(history, guides, self.test))
        view.partial = True        # reports built from this view say that part of the knowledge was not searched
        return view

    def test_incident(self, incident_id: str) -> dict:
        try:
            return self._test_by_id[incident_id]
        except KeyError:
            raise KeyError(f"{incident_id} is not a test incident (ids look like INC-T-0001)") from None

    def past_incident(self, incident_id: str) -> dict:
        return self._history_by_id[incident_id]

    def guide(self, tsg_id: str) -> dict:
        return self._tsg_by_id[tsg_id]
