"""Experiment 13: a pre-trained embedding model against the lexical rankers.

    python -m triage.cli embed-experiments                       # wordllama, no download, no key
    python -m triage.cli embed-experiments --backend fastembed   # transformer encoder + cross-encoder
    python -m triage.cli embed-experiments --backend openai      # API embeddings (needs a key)

Kept apart from experiments.py because it needs an optional package and, for two of the
three backends, a model download or an API key. The questions it answers:

  a. Does a pre-trained embedding model retrieve better than TF-IDF on this data?
  b. Does it help when the query is thin (title only), where wording differs most?
  c. Does fusing the lexical and the dense ranking beat either one?
  d. Can dense similarity tell a repeat from a lookalike? (Experiment 4 asked this of TF-IDF.)
  e. Does approximate search lose neighbours the same way on real embeddings? (Experiment 7.)
  f. Does a cross-encoder improve the top of the ranking? (Only if the backend has one.)

Nothing is tuned here, so there is no dev/eval choice to make: every number is measured on
the eval half with fixed settings.

WHERE THE RESULTS GO
    The model that ships with the repository (wordllama) writes results/embeddings.json and
    results/EMBEDDINGS.md, and the README table is generated from them. Any other model
    writes files named after itself and leaves the README alone. The README's wording
    describes the shipped run and is checked against it by tests, so trying a second model
    must not silently replace the numbers that wording is about.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .embeddings import (CachedEmbedder, CrossEncoder, DenseIndex, Embedder, WordLlamaEmbedder, make_cross_encoder,
                         make_embedder)
from .experiments import (IVF_PROBES, TOP_K, ivf_report, paired_text, pct, rank_metrics, ranks_for, replace_block,
                          right_guide, same_cause)
from .metrics import first_relevant_rank, paired_comparison
from .retrieval import BM25Index, LsaIndex, RankFusion, Retriever, TfidfIndex, incident_text, tsg_text
from .store import KnowledgeBase

README_START, README_END = "<!-- embeddings:start -->", "<!-- embeddings:end -->"
SHIPPED_MODEL = WordLlamaEmbedder.name      # the model whose results are committed and shown in the README
RERANK_POOL = 20            # candidates handed to the cross-encoder
THIN = ("title",)           # the thin query of experiment 2


def result_paths(results_dir: str | Path, model: str) -> tuple[Path, Path]:
    """The JSON file and the Markdown report for one model's run (see WHERE THE RESULTS GO)."""
    suffix = "" if model == SHIPPED_MODEL else "_" + re.sub(r"[^A-Za-z0-9.-]+", "_", model).strip("_")
    out = Path(results_dir)
    return out / f"embeddings{suffix}.json", out / f"EMBEDDINGS{suffix}.md"


def _top1(ranks: list[int | None]) -> list[bool]:
    return [r == 1 for r in ranks]


def run_dense(data_dir: str | Path = "data", results_dir: str | Path = "results", backend: str = "wordllama",
              model: str | None = None, cache_dir: str | Path | None = ".cache/embeddings",
              embedder: Embedder | None = None, cross_encoder: CrossEncoder | None = None) -> dict:
    """Run experiment 13 and write its two result files (result_paths says where).

    `embedder` and `cross_encoder` exist so that tests can pass small fakes.
    """
    kb = KnowledgeBase(data_dir)
    evaluation = [i for i in kb.test if i["split"] == "eval"]
    embedder = embedder or make_embedder(backend, model, cache_dir)
    try:
        return _run_dense(kb, evaluation, results_dir, embedder, cross_encoder or make_cross_encoder(backend))
    finally:
        close = getattr(embedder, "close", None)         # the API backend holds connections open
        if close:
            close()


def _run_dense(kb: KnowledgeBase, evaluation: list[dict], results_dir: str | Path, embedder: Embedder,
               cross_encoder: CrossEncoder | None) -> dict:
    incident_texts = [incident_text(i) for i in kb.history]
    guide_texts = [tsg_text(t) for t in kb.tsgs]
    if isinstance(embedder, CachedEmbedder):
        # Embed every text the experiment will need in one go. The searches below ask for one
        # query at a time; with an API model that would be several hundred small requests.
        # Asked for together, the same texts go out in a few batches, and every later lookup
        # is answered from the cache.
        queries = [incident_text(inc, fields) for inc in evaluation for fields in (("title", "summary", "logs"), THIN)]
        embedder.embed(incident_texts + guide_texts + queries)
    # One index per ranking method and corpus. The lexical ones are rebuilt here so that all
    # methods are compared on exactly the same documents and queries.
    indexes = {
        "past_incidents": {"tfidf": TfidfIndex(incident_texts), "lsa": LsaIndex(incident_texts),
                           "dense": DenseIndex(incident_texts, embedder)},
        "guides": {"tfidf": TfidfIndex(guide_texts), "lsa": LsaIndex(guide_texts),
                   "dense": DenseIndex(guide_texts, embedder)},
    }
    bm25 = {"past_incidents": BM25Index(incident_texts), "guides": BM25Index(guide_texts)}
    for corpus, by_method in indexes.items():
        by_method["fusion_bm25_dense"] = RankFusion([bm25[corpus], by_method["dense"]])
        by_method["fusion_tfidf_dense"] = RankFusion([by_method["tfidf"], by_method["dense"]])
    docs = {"past_incidents": kb.history, "guides": kb.tsgs}
    relevant = {"past_incidents": same_cause, "guides": right_guide}

    def ranks(corpus: str, method: str, fields=("title", "summary", "logs")) -> list[int | None]:
        retriever = Retriever(docs[corpus], incident_text, index=indexes[corpus][method])
        return ranks_for(retriever, evaluation, relevant[corpus], fields)

    # a + c. Full queries: every method on both corpora, each compared with TF-IDF pair by pair.
    full = {corpus: {method: ranks(corpus, method) for method in by_method} for corpus, by_method in indexes.items()}
    retrieval = {method: {corpus: rank_metrics(full[corpus][method]) for corpus in full}
                 for method in indexes["past_incidents"]}
    paired = {method: {corpus: paired_comparison(_top1(full[corpus]["tfidf"]), _top1(full[corpus][method]))
                       for corpus in full}
              for method in indexes["past_incidents"] if method != "tfidf"}

    # b. Thin queries: the title alone.
    thin = {corpus: {method: ranks(corpus, method, THIN) for method in ("tfidf", "dense")} for corpus in indexes}
    thin_queries = {corpus: {"tfidf": rank_metrics(thin[corpus]["tfidf"]), "dense": rank_metrics(thin[corpus]["dense"]),
                             "paired_dense_vs_tfidf": paired_comparison(_top1(thin[corpus]["tfidf"]),
                                                                        _top1(thin[corpus]["dense"]))}
                    for corpus in thin}

    # d. Repeats: is the nearest past incident the one being repeated?
    repeats = [i for i in evaluation if i["labels"]["duplicate_of"]]
    nearest_is_original = {
        method: sum(1 for inc in repeats
                    if kb.history[indexes["past_incidents"][method].search(incident_text(inc), 1)[0][0]]["id"]
                    == inc["labels"]["duplicate_of"])
        for method in ("tfidf", "dense")}

    # e. Approximate search over the embedding vectors.
    dense = indexes["past_incidents"]["dense"]
    queries = [dense.embed(incident_text(inc)) for inc in evaluation]
    approximate = {"dimensions": dense.dim, **ivf_report(np.asarray(dense.docs, dtype=float), queries, kb.history,
                                                         evaluation)}

    results = {
        "meta": {"model": embedder.name, "dimensions": dense.dim, "eval_incidents": len(evaluation),
                 "past_incidents": len(kb.history), "guides": len(kb.tsgs), "numpy": np.__version__,
                 "cross_encoder": cross_encoder.name if cross_encoder else None},
        "retrieval": retrieval,
        "paired_vs_tfidf": paired,
        "thin_queries": thin_queries,
        "recurrence": {"eval_recurrences": len(repeats), "nearest_neighbour_is_the_original": nearest_is_original},
        "approximate_search": approximate,
        "cross_encoder": _cross_encoder(kb, evaluation, indexes["past_incidents"]["tfidf"], full, cross_encoder),
    }
    json_path, markdown_path = result_paths(results_dir, embedder.name)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    markdown_path.write_text(to_markdown(results), encoding="utf-8", newline="\n")
    return results


def _cross_encoder(kb: KnowledgeBase, evaluation: list[dict], first_stage: TfidfIndex, full: dict,
                   cross_encoder: CrossEncoder | None) -> dict | None:
    """f. Two-stage retrieval: TF-IDF proposes RERANK_POOL candidates, the cross-encoder orders them."""
    if cross_encoder is None:
        return None
    reranked = []
    for inc in evaluation:
        query = incident_text(inc)
        pool = [i for i, _ in first_stage.search(query, RERANK_POOL)]
        scores = cross_encoder.score(query, [incident_text(kb.history[i]) for i in pool])
        order = [pool[j] for j in np.argsort(-np.asarray(scores), kind="stable")[:TOP_K]]
        reranked.append(first_relevant_rank([same_cause(kb.history[i], inc) for i in order]))
    return {"model": cross_encoder.name, "pool": RERANK_POOL, "reranked": rank_metrics(reranked),
            "paired_vs_tfidf": paired_comparison(_top1(full["past_incidents"]["tfidf"]), _top1(reranked))}


# --- reporting --------------------------------------------------------------------------
LABELS = {"tfidf": "TF-IDF", "lsa": "LSA (fitted on this data)", "dense": "Pre-trained embeddings",
          "fusion_bm25_dense": "Rank fusion: BM25 + embeddings",
          "fusion_tfidf_dense": "Rank fusion: TF-IDF + embeddings"}


def summary_markdown(r: dict) -> str:
    """The README block for experiment 13: one row per question, numbers only."""
    ret, paired, thin, rec, ivf = r["retrieval"], r["paired_vs_tfidf"], r["thin_queries"], r["recurrence"], \
        r["approximate_search"]
    nearest = rec["nearest_neighbour_is_the_original"]
    p1 = ivf["by_nprobe"]["1"]
    rows = [
        ("Does it beat TF-IDF?",
         f"hit@1 on past incidents: embeddings {pct(ret['dense']['past_incidents']['hit@1'])}, TF-IDF "
         f"{pct(ret['tfidf']['past_incidents']['hit@1'])} ({paired_text(paired['dense']['past_incidents'])}). "
         f"Guides: {pct(ret['dense']['guides']['hit@1'])} against {pct(ret['tfidf']['guides']['hit@1'])} "
         f"({paired_text(paired['dense']['guides'])})."),
        ("Does it help on thin queries?",
         f"Title only, right guide at rank 1: embeddings {pct(thin['guides']['dense']['hit@1'])}, TF-IDF "
         f"{pct(thin['guides']['tfidf']['hit@1'])} ({paired_text(thin['guides']['paired_dense_vs_tfidf'])}). "
         f"Past incidents: {pct(thin['past_incidents']['dense']['hit@1'])} against "
         f"{pct(thin['past_incidents']['tfidf']['hit@1'])} "
         f"({paired_text(thin['past_incidents']['paired_dense_vs_tfidf'])})."),
        ("Does fusing lexical and dense help?",
         f"Rank fusion of TF-IDF and embeddings: {pct(ret['fusion_tfidf_dense']['past_incidents']['hit@1'])} on past "
         f"incidents ({paired_text(paired['fusion_tfidf_dense']['past_incidents'])}), "
         f"{pct(ret['fusion_tfidf_dense']['guides']['hit@1'])} on guides "
         f"({paired_text(paired['fusion_tfidf_dense']['guides'])})."),
        ("Can dense similarity find repeats?",
         f"The nearest past incident is the one being repeated for {nearest['dense']} of {rec['eval_recurrences']} "
         f"repeats (TF-IDF: {nearest['tfidf']})."),
        ("Does approximate search lose neighbours here too?",
         f"Probing 1 of {ivf['clusters']} clusters compares {pct(p1['vectors_compared'])} of the vectors and finds "
         f"{pct(p1['recall@5'])} of the true top 5."),
    ]
    if r["cross_encoder"]:
        ce = r["cross_encoder"]
        rows.append(("Does a cross-encoder help?",
                     f"Re-ranking TF-IDF's top {ce['pool']} with `{ce['model']}`: hit@1 "
                     f"{pct(ce['reranked']['hit@1'])} ({paired_text(ce['paired_vs_tfidf'])})."))
    lines = [f"Model: `{r['meta']['model']}`, {r['meta']['dimensions']} dimensions. Comparisons in brackets are "
             "against TF-IDF on the same incidents.", "",
             "| Question | Measured on the eval half |", "|---|---|"]
    lines += [f"| {question} | {finding} |" for question, finding in rows]
    return "\n".join(lines) + "\n"


def to_markdown(r: dict) -> str:
    """Full tables for the Markdown report of one model's run."""
    m = r["meta"]
    lines = ["# Experiment 13: pre-trained embeddings", "",
             f"Model: `{m['model']}`, {m['dimensions']} dimensions. Measured on {m['eval_incidents']} held-out "
             f"synthetic incidents against {m['past_incidents']} past incidents and {m['guides']} guides. Nothing is "
             "tuned in this experiment.", "",
             "Generated by the `embed-experiments` command. Do not edit by hand.", "",
             "## Retrieval with the full query (title + summary + logs)", "",
             "| Method | Past incidents hit@1 | hit@3 | MRR | against TF-IDF | Guides hit@1 | hit@3 | MRR "
             "| against TF-IDF |",
             "|---|---|---|---|---|---|---|---|---|"]
    for method, label in LABELS.items():
        p, g = r["retrieval"][method]["past_incidents"], r["retrieval"][method]["guides"]
        versus = r["paired_vs_tfidf"].get(method)
        vp, vg = (paired_text(versus["past_incidents"]), paired_text(versus["guides"])) if versus else ("-", "-")
        lines.append(f"| {label} | {pct(p['hit@1'])} | {pct(p['hit@3'])} | {p['mrr']:.3f} | {vp} | "
                     f"{pct(g['hit@1'])} | {pct(g['hit@3'])} | {g['mrr']:.3f} | {vg} |")
    lines += ["", "## Thin queries (title only)", "",
              "| Corpus | TF-IDF hit@1 | Embeddings hit@1 | Embeddings against TF-IDF |", "|---|---|---|---|"]
    for corpus, label in (("past_incidents", "Past incidents"), ("guides", "Guides")):
        t = r["thin_queries"][corpus]
        lines.append(f"| {label} | {pct(t['tfidf']['hit@1'])} | {pct(t['dense']['hit@1'])} | "
                     f"{paired_text(t['paired_dense_vs_tfidf'])} |")
    lines += ["", "The baseline in this report is TF-IDF for both corpora. Experiment 2 ranks guides with the method "
              "chosen on dev, which need not be TF-IDF, so its title-only figure for guides is not the one above."]
    rec = r["recurrence"]
    nearest = rec["nearest_neighbour_is_the_original"]
    lines += ["", "## Repeats", "",
              f"The nearest past incident is the one being repeated for {nearest['dense']} of the "
              f"{rec['eval_recurrences']} repeats with embeddings and {nearest['tfidf']} with TF-IDF.",
              "", "## Approximate search over the embedding vectors", ""]
    if max(nearest.values()) < rec["eval_recurrences"] / 2:
        lines[-4] += (" Neither finds most repeats by similarity, so the identifier rule of experiment 4 is still "
                      "needed.")
    a = r["approximate_search"]
    lines += [f"{a['vectors']} vectors of {a['dimensions']} dimensions, {a['clusters']} clusters, cluster purity by "
              f"root cause {pct(a['cluster_purity'])}. Exact search gives {pct(a['exact_hit@1'])} hit@1.", "",
              "| Clusters probed | Vectors compared | Recall of the true top 5 | hit@1 |", "|---|---|---|---|"]
    lines += [f"| {n} | {pct(a['by_nprobe'][str(n)]['vectors_compared'])} | {pct(a['by_nprobe'][str(n)]['recall@5'])} "
              f"| {pct(a['by_nprobe'][str(n)]['hit@1'])} |" for n in IVF_PROBES]
    ce = r["cross_encoder"]
    lines += ["", "## Cross-encoder re-ranking", ""]
    if ce:
        v = ce["reranked"]
        lines += [f"TF-IDF proposes {ce['pool']} candidates and `{ce['model']}` orders them: hit@1 {pct(v['hit@1'])}, "
                  f"hit@3 {pct(v['hit@3'])}, MRR {v['mrr']:.3f} ({paired_text(ce['paired_vs_tfidf'])} against TF-IDF "
                  "alone)."]
    else:
        lines += ["Not run: this backend has no cross-encoder. Use `--backend fastembed`."]
    return "\n".join(lines) + "\n"


def update_readme(results: dict, path: str | Path = "README.md") -> bool:
    """Rewrite the experiment 13 block of the README. True if the file changed."""
    return replace_block(path, README_START, README_END, summary_markdown(results))
