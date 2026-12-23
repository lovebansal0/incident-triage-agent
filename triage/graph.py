"""Graph retrieval over an incident knowledge graph.

WHAT A KNOWLEDGE GRAPH ADDS TO TEXT SEARCH
    Text search compares one document with another. It cannot follow a chain such as
    "this incident names build 7.4.2, build 7.4.2 appears in incident INC-H-0031, that
    incident was a bad deployment, bad deployments are fixed with guide TSG-009". A graph
    stores exactly such links, and a walk over it can connect things that share no words.

THE GRAPH BUILT HERE
    Nodes: past incidents, services, regions, artifacts (rare identifiers such as a build
    id), root causes, guides and teams. Edges connect an incident to its service, region,
    artifacts and root cause, and a root cause to its guide and owning team.

HOW A NEW INCIDENT IS ANSWERED
    The new incident is linked to the graph through what is known about it: its service,
    its region, any artifact it names, and the past incidents text search returned. These
    starting points are called seeds. Personalized PageRank then spreads that evidence
    through the graph: imagine a walker that keeps stepping to a neighbouring node and,
    with some probability, jumps back to a seed. Nodes the walker visits often are closely
    connected to the evidence. The root-cause node visited most is the prediction, and the
    route from the seeds to it is a readable explanation.

WHAT THIS IS NOT
    This is graph-based retrieval over a hand-built entity graph. It is not Microsoft's
    GraphRAG, which extracts entities with an LLM and summarises graph communities.

WHAT THE EXPERIMENT FOUND
    On this data the graph does not beat a plain vote among neighbours by more than chance,
    and without text search it is weak (experiment 6). Its use here is the explanation
    (`triage --explain`).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .data_gen import CATEGORY_BY_KEY, SERVICE_TEAM
from .retrieval import BM25Index, Hit, incident_text
from .routing import rare_identifiers

# How strongly each kind of link carries evidence. A shared artifact says a lot, a shared
# region very little. These are hand-set constants, not tuned on any data.
EDGE_WEIGHTS = {"service": 1.0, "region": 0.3, "artifact": 2.0, "cause": 1.5, "guide": 1.0, "team": 1.0}
# The restart probability experiment 6 selects on the dev split; tests/test_experiments.py
# fails if the two ever disagree.
DEFAULT_RESTART = 0.3
# How many of the nearest past incidents are starting points when one incident is explained.
EXPLAIN_HITS = 10


class IncidentGraph:
    def __init__(self, history: Sequence[dict], lexical: BM25Index):
        self.lexical = lexical
        self.index: dict[tuple[str, str], int] = {}      # (kind, name) -> node number
        self.nodes: list[tuple[str, str]] = []           # node number -> (kind, name)
        edges: list[tuple[int, int, float]] = []

        def node(kind: str, name: str) -> int:
            """Number of the node, creating it the first time it is mentioned."""
            key = (kind, name)
            if key not in self.index:
                self.index[key] = len(self.nodes)
                self.nodes.append(key)
            return self.index[key]

        for inc in history:
            i = node("incident", inc["id"])
            edges.append((i, node("service", inc["service"]), EDGE_WEIGHTS["service"]))
            edges.append((i, node("region", inc["region"]), EDGE_WEIGHTS["region"]))
            edges.append((i, node("cause", inc["root_cause"]), EDGE_WEIGHTS["cause"]))
            for artifact in rare_identifiers(incident_text(inc), lexical):
                edges.append((i, node("artifact", artifact), EDGE_WEIGHTS["artifact"]))
            cause = node("cause", inc["root_cause"])
            edges.append((cause, node("guide", inc["tsg_id"]), EDGE_WEIGHTS["guide"]))
            owner = CATEGORY_BY_KEY[inc["root_cause"]].owner
            if owner != SERVICE_TEAM:                    # causes owned by "whoever owns the service" get no team node
                edges.append((cause, node("team", owner), EDGE_WEIGHTS["team"]))

        n = len(self.nodes)
        adjacency = np.zeros((n, n))
        for a, b, w in edges:
            adjacency[a, b] = adjacency[b, a] = w          # undirected; repeated edges are not summed
        # Transition matrix: column j holds the probabilities of stepping from node j to each
        # neighbour, proportional to edge weight. Each column sums to 1.
        column_sums = adjacency.sum(axis=0)
        self.transition = adjacency / np.where(column_sums == 0, 1.0, column_sums)
        self.adjacency = adjacency
        self.cause_nodes = [i for i, (kind, _) in enumerate(self.nodes) if kind == "cause"]

    def seeds(self, incident: dict, hits: Sequence[Hit] = (), use_entities: bool = True) -> np.ndarray:
        """Where the walk restarts: the incident's entities and the text hits (weighted by rank).

        The result is a probability distribution over nodes (it sums to 1), or all zeros
        when nothing about the incident is in the graph.
        """
        s = np.zeros(len(self.nodes))
        if use_entities:
            for key, weight in ((("service", incident["service"]), 0.5), (("region", incident["region"]), 0.2)):
                if key in self.index:
                    s[self.index[key]] += weight
            for artifact in rare_identifiers(incident_text(incident), self.lexical):
                if ("artifact", artifact) in self.index:
                    s[self.index[("artifact", artifact)]] += 1.0
        for hit in hits:
            s[self.index[("incident", hit.doc["id"])]] += 1.0 / hit.rank     # rank 1 counts 1, rank 2 counts 1/2, ...
        total = s.sum()
        return s / total if total else s

    def pagerank(self, seeds: np.ndarray, restart: float = DEFAULT_RESTART, iterations: int = 30) -> np.ndarray:
        """Personalized PageRank by power iteration.

        p holds, for every node, the probability that the walker is there. One iteration
        moves the walker one step: with probability `restart` it jumps back to a seed,
        otherwise it follows an edge. After enough steps p stops changing.
        A high `restart` keeps the walker close to the evidence; a low one lets it roam.
        """
        p = seeds.copy()
        for _ in range(iterations):
            p = restart * seeds + (1 - restart) * (self.transition @ p)
        return p

    def predict_cause(self, incident: dict, hits: Sequence[Hit] = (), restart: float = DEFAULT_RESTART,
                      use_entities: bool = True) -> str | None:
        """The root-cause node the walk visits most, or None if there was no evidence to start from."""
        seeds = self.seeds(incident, hits, use_entities)
        if not seeds.any():
            return None
        p = self.pagerank(seeds, restart)
        return self.nodes[max(self.cause_nodes, key=lambda i: p[i])][1]

    def explain(self, incident: dict, hits: Sequence[Hit] = (), restart: float = DEFAULT_RESTART) -> list[str]:
        """Readable paths from the incident's evidence to the predicted cause, guide and team."""
        seeds = self.seeds(incident, hits)
        p = self.pagerank(seeds, restart)
        cause_node = max(self.cause_nodes, key=lambda i: p[i])
        cause = self.nodes[cause_node][1]
        # What hangs off the cause: its guide and, for causes with a fixed owner, its team.
        tails = [f"{kind} {name}" for kind, name in (self.nodes[j] for j in np.flatnonzero(self.adjacency[cause_node]))
                 if kind in ("guide", "team")]
        tail = "".join(f" -> {t}" for t in sorted(tails))
        paths = []
        for seed in np.argsort(-seeds, kind="stable")[:6]:      # the six strongest pieces of evidence
            if seeds[seed] == 0:
                break
            kind, name = self.nodes[seed]
            if kind == "incident":
                if self.adjacency[seed, cause_node]:
                    paths.append(f"similar incident {name} -> cause {cause}{tail}")
                continue
            # A service, region or artifact reaches the cause through the incidents it is linked to.
            via = [self.nodes[j][1] for j in np.flatnonzero(self.adjacency[seed]) if self.adjacency[j, cause_node]]
            if via:
                more = f" (+{len(via) - 1} more)" if len(via) > 1 else ""
                paths.append(f"{kind} {name} -> incident {via[0]}{more} -> cause {cause}{tail}")
        return paths


def explain_incident(incident: dict, kb) -> tuple[str | None, list[str]]:
    """The cause the graph predicts for one incident and the paths that lead to it.

    This is what `triage --explain` prints and what the demo page shows. `kb` is the
    knowledge base as the acting user may see it (store.py), so a restricted incident is
    neither a starting point nor a step on a path.
    """
    graph = IncidentGraph(kb.history, kb.lexical)
    hits = kb.incidents.search(incident_text(incident), EXPLAIN_HITS)
    return graph.predict_cause(incident, hits), graph.explain(incident, hits)
