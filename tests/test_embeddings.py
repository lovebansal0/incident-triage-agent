"""Embeddings: the interface, the cache, rank fusion over any rankers, and experiment 13.

Most tests use FakeEmbedder, a tiny hashing model with no dependencies, so they run
everywhere. The tests at the bottom use the real pre-trained model and are skipped when the
optional package is not installed.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tests.versions import reason_to_skip
from triage.embeddings import CachedEmbedder, DenseIndex, OpenAIEmbedder, make_cross_encoder, make_embedder
from triage.experiments_dense import (README_END, README_START, SHIPPED_MODEL, result_paths, run_dense,
                                      summary_markdown, to_markdown)
from triage.retrieval import BM25Index, RankFusion, Retriever, TfidfIndex, tokenize

REPO = Path(__file__).resolve().parents[1]


class FakeEmbedder:
    """Bag of hashed words in 64 dimensions. Not a good model; a predictable one."""
    name = "fake/hash 64"

    def __init__(self):
        self.calls, self.texts = 0, 0

    def embed(self, texts):
        self.calls += 1
        self.texts += len(texts)
        rows = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in zip(rows, texts):
            for word in tokenize(text):
                row[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        return rows / np.where(norms == 0, 1.0, norms)


class FakeCrossEncoder:
    """Scores a pair by the share of query words found in the document."""
    name = "fake/overlap"

    def score(self, query, documents):
        words = set(tokenize(query))
        return np.array([len(words & set(tokenize(d))) / max(1, len(words)) for d in documents])


DOCS = ["certificate expired on the gateway", "disk is full on the storage node", "dns lookups time out",
        "the gateway certificate will expire soon"]


# --- DenseIndex ---------------------------------------------------------------------------
def test_dense_index_ranks_by_cosine_similarity():
    index = DenseIndex(DOCS, FakeEmbedder())
    assert (index.n, index.dim) == (4, 64)
    best, score = index.search("disk is full on the storage node", 1)[0]
    assert best == 1 and score == pytest.approx(1.0)
    assert all(-1.0001 <= s <= 1.0001 for s in index.scores("certificate gateway"))
    assert [i for i, _ in index.search("gateway certificate", 2)] in ([0, 3], [3, 0])


def test_a_retriever_can_wrap_an_index_built_elsewhere():
    docs = [{"id": i, "text": t} for i, t in enumerate(DOCS)]
    retriever = Retriever(docs, lambda d: d["text"], index=DenseIndex(DOCS, FakeEmbedder()))
    assert retriever.method == "dense" and retriever.search("dns lookups", 1)[0].doc["id"] == 2


# --- cache --------------------------------------------------------------------------------
def test_cache_computes_each_text_once_and_survives_a_restart(tmp_path):
    inner = FakeEmbedder()
    cached = CachedEmbedder(inner, tmp_path)
    first = cached.embed(["alpha beta", "gamma", "alpha beta"])            # a duplicate inside one call
    assert (cached.misses, cached.hits, inner.texts) == (2, 1, 2)
    assert np.array_equal(first[0], first[2])
    second = cached.embed(["gamma", "alpha beta"])
    assert (cached.misses, cached.hits, inner.calls) == (2, 3, 1)          # nothing new was computed
    assert np.array_equal(second[1], first[0])

    class MustNotBeCalled(FakeEmbedder):
        def embed(self, texts):
            raise AssertionError("the cache on disk should have answered")

    reopened = CachedEmbedder(MustNotBeCalled(), tmp_path)
    assert np.allclose(reopened.embed(["alpha beta"])[0], first[0])
    assert [p.name for p in tmp_path.iterdir()] == ["fake_hash_64.npz"]    # one file per model, safe file name


def test_backend_names_are_checked():
    with pytest.raises(ValueError, match="unknown embedding backend"):
        make_embedder("word2vec")
    assert make_cross_encoder("wordllama") is None and make_cross_encoder("openai") is None


def test_api_embedder_sends_batches_and_returns_unit_vectors():
    class FakeService:
        batches: list[int] = []

        async def generate_embeddings(self, texts):
            self.batches.append(len(texts))
            return np.array([[3.0, 4.0]] * len(texts))                     # length 5, to check normalisation

    service = FakeService()
    vectors = OpenAIEmbedder(model="m", batch_size=2, service=service).embed(["a", "b", "c", "d", "e"])
    assert service.batches == [2, 2, 1]
    assert vectors.shape == (5, 2) and np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_api_embedder_keeps_one_event_loop_for_all_its_calls():
    """An API client's open connections belong to the event loop they were opened on. A new
    loop per call would leave every second request on a connection whose loop is closed."""
    import asyncio

    class RecordsItsLoop:
        loops: list = []

        async def generate_embeddings(self, texts):
            self.loops.append(asyncio.get_running_loop())
            return np.ones((len(texts), 2))

    service = RecordsItsLoop()
    embedder = OpenAIEmbedder(model="m", service=service)
    for text in ("a", "b", "c"):
        embedder.embed([text])
    assert len(service.loops) == 3 and all(loop is service.loops[0] for loop in service.loops)
    assert not service.loops[0].is_closed()
    embedder.close()
    embedder.close()                                                       # closing twice is harmless
    assert service.loops[0].is_closed()


def test_api_embedder_survives_repeated_calls_over_real_connections():
    """The failure above cannot be seen with a stand-in service, which opens no connections.
    Here a local HTTP server plays the API, and the real connector talks to it over a real
    socket. With one event loop per call, the second call failed with "Event loop is closed"."""
    pytest.importorskip("semantic_kernel")
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import httpx
    from openai import AsyncOpenAI
    from semantic_kernel.connectors.ai.open_ai import OpenAITextEmbedding

    class LocalApi(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"                                      # keeps connections open, like the real API

        def do_POST(self):
            texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
            body = json.dumps({"object": "list", "model": "m", "usage": {"prompt_tokens": 1, "total_tokens": 1},
                               "data": [{"object": "embedding", "index": i, "embedding": [3.0, 4.0]}
                                        for i in range(len(texts))]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):                                      # keep the test output quiet
            pass

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), LocalApi)
    except OSError:
        pytest.skip("cannot open a local port on this machine")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # trust_env=False: talk to the local server directly, whatever proxy the machine is set up with.
        client = AsyncOpenAI(api_key="test-key", base_url=f"http://127.0.0.1:{server.server_port}/v1", max_retries=0,
                             http_client=httpx.AsyncClient(trust_env=False))
        embedder = OpenAIEmbedder(model="m", service=OpenAITextEmbedding(ai_model_id="m", async_client=client))
        vectors = [embedder.embed([f"text {n}"]) for n in range(6)]
        embedder.close()
    finally:
        server.shutdown()
        server.server_close()
    assert all(v.shape == (1, 2) and np.allclose(v, [[0.6, 0.8]]) for v in vectors)


# --- rank fusion --------------------------------------------------------------------------
def test_fusing_a_ranker_with_itself_changes_nothing():
    bm25 = BM25Index(DOCS)
    for query in ("certificate gateway", "disk full", "dns"):
        assert [i for i, _ in RankFusion([bm25, bm25]).search(query, 4)] == [i for i, _ in bm25.search(query, 4)]


def test_fusion_uses_ranks_so_score_scales_do_not_matter():
    class Scaled(TfidfIndex):
        def scores(self, query):
            return 1000 * super().scores(query)

    plain, scaled = RankFusion([BM25Index(DOCS), TfidfIndex(DOCS)]), RankFusion([BM25Index(DOCS), Scaled(DOCS)])
    assert np.allclose(plain.scores("gateway certificate expired"), scaled.scores("gateway certificate expired"))


# --- experiment 13 with fakes -------------------------------------------------------------
def test_experiment_13_runs_with_any_embedder_and_cross_encoder(data_dir, tmp_path):
    results = run_dense(data_dir, tmp_path, embedder=FakeEmbedder(), cross_encoder=FakeCrossEncoder())
    assert results["meta"]["model"] == "fake/hash 64" and results["meta"]["cross_encoder"] == "fake/overlap"
    assert set(results["retrieval"]) == {"tfidf", "lsa", "dense", "fusion_bm25_dense", "fusion_tfidf_dense"}
    assert set(results["paired_vs_tfidf"]) == set(results["retrieval"]) - {"tfidf"}
    assert results["approximate_search"]["by_nprobe"]["16"]["recall@5"] == 1.0
    assert results["cross_encoder"]["pool"] == 20 and 0 <= results["cross_encoder"]["reranked"]["hit@1"] <= 1
    json_path, markdown_path = result_paths(tmp_path, "fake/hash 64")
    assert json.loads(json_path.read_text()) == json.loads(json.dumps(results))
    assert markdown_path.read_text() == to_markdown(json.loads(json.dumps(results)))
    assert "Does a cross-encoder help?" in summary_markdown(results)


def test_only_the_shipped_model_writes_the_files_the_readme_is_built_from(data_dir, tmp_path):
    """Trying a second model must not replace the numbers the README's wording is about."""
    assert [p.name for p in result_paths("results", SHIPPED_MODEL)] == ["embeddings.json", "EMBEDDINGS.md"]
    assert [p.name for p in result_paths("results", "fastembed:BAAI/bge-small-en-v1.5")] == [
        "embeddings_fastembed_BAAI_bge-small-en-v1.5.json", "EMBEDDINGS_fastembed_BAAI_bge-small-en-v1.5.md"]
    run_dense(data_dir, tmp_path, embedder=FakeEmbedder())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["EMBEDDINGS_fake_hash_64.md", "embeddings_fake_hash_64.json"]


def test_a_run_with_another_model_leaves_the_readme_alone(data_dir, tmp_path, monkeypatch, capsys):
    from triage.cli import main
    monkeypatch.setattr("triage.experiments_dense.make_embedder", lambda *args, **kwargs: FakeEmbedder())
    monkeypatch.setattr("triage.experiments_dense.make_cross_encoder", lambda *args, **kwargs: FakeCrossEncoder())
    monkeypatch.chdir(tmp_path)
    readme = f"before\n{README_START}\nthe shipped table\n{README_END}\nafter\n"
    (tmp_path / "README.md").write_text(readme)
    assert main(["--data", str(data_dir), "--results", "out", "embed-experiments", "--backend", "fastembed"]) == 0
    assert (tmp_path / "README.md").read_text() == readme
    printed = capsys.readouterr().out
    assert "Saved out/embeddings_fake_hash_64.json and out/EMBEDDINGS_fake_hash_64.md" in printed
    assert "was not changed" in printed and "Does a cross-encoder help?" in printed


def test_a_model_that_cannot_be_loaded_is_reported_in_one_line(data_dir, tmp_path, monkeypatch, capsys):
    fastembed = pytest.importorskip("fastembed")
    from triage.cli import main

    def no_download(*args, **kwargs):
        raise ValueError("Could not load model from any source.")

    monkeypatch.setattr(fastembed.TextEmbedding, "__init__", no_download)
    monkeypatch.chdir(tmp_path)
    assert main(["--data", str(data_dir), "--results", "out", "embed-experiments", "--backend", "fastembed"]) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: fastembed could not load the model 'BAAI/bge-small-en-v1.5'")
    assert error.count("\n") == 1 and not (tmp_path / "out").exists()


def test_a_caching_embedder_is_asked_for_everything_in_one_call(data_dir, tmp_path):
    """With an API model, one request per query would be several hundred requests. Asked for
    together, the texts go out in a few batches and every later lookup is a cache hit."""
    inner = FakeEmbedder()
    cached = CachedEmbedder(inner, tmp_path / "cache")
    batched = run_dense(data_dir, tmp_path / "batched", embedder=cached)
    assert inner.calls == 1 and inner.texts == cached.misses > 480 + 15
    assert cached.hits > cached.misses                                  # the searches were answered from the cache
    one_by_one = run_dense(data_dir, tmp_path / "one_by_one", embedder=FakeEmbedder())
    assert json.dumps(batched, sort_keys=True) == json.dumps(one_by_one, sort_keys=True)     # same numbers either way


def test_without_a_cross_encoder_the_report_says_it_was_not_run(data_dir, tmp_path):
    results = run_dense(data_dir, tmp_path, embedder=FakeEmbedder())
    assert results["cross_encoder"] is None
    assert "Not run: this backend has no cross-encoder." in to_markdown(results)
    assert "cross-encoder" not in summary_markdown(results)


# --- the committed results of experiment 13 -----------------------------------------------
@pytest.fixture(scope="module")
def committed():
    return json.loads((REPO / "results" / "embeddings.json").read_text(encoding="utf-8"))


def test_embedding_tables_are_generated_from_the_committed_results(committed):
    assert (REPO / "results" / "EMBEDDINGS.md").read_text(encoding="utf-8") == to_markdown(committed)
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert f"{README_START}\n{summary_markdown(committed)}{README_END}" in readme


def test_what_the_readme_says_about_embeddings_is_what_the_numbers_say(committed):
    """Guards the prose around the experiment 13 table. It is about the committed run only."""
    retrieval, paired = committed["retrieval"], committed["paired_vs_tfidf"]
    past = {method: retrieval[method]["past_incidents"]["hit@1"] for method in retrieval}
    assert past["tfidf"] > past["fusion_tfidf_dense"] > past["dense"] > past["lsa"]
    assert paired["dense"]["past_incidents"]["p_value"] < 0.05              # TF-IDF is ahead beyond chance
    assert paired["dense"]["guides"]["p_value"] > 0.05                      # on guides there is no difference
    thin = committed["thin_queries"]
    assert all(thin[corpus]["dense"]["hit@1"] < thin[corpus]["tfidf"]["hit@1"] for corpus in thin)
    repeats = committed["recurrence"]
    assert max(repeats["nearest_neighbour_is_the_original"].values()) < repeats["eval_recurrences"] / 4
    probes = committed["approximate_search"]["by_nprobe"]
    assert probes["1"]["recall@5"] < 0.75 and probes["16"]["recall@5"] == 1.0
    assert committed["cross_encoder"] is None                               # no cross-encoder has been run


# --- the real pre-trained model (optional package) ----------------------------------------
def test_pretrained_model_places_a_paraphrase_closer_than_an_unrelated_sentence():
    pytest.importorskip("wordllama")
    from triage.embeddings import WordLlamaEmbedder

    model = WordLlamaEmbedder()
    v = model.embed(["users asked to sign in repeatedly", "people have to log in again and again",
                     "disk is full on the node"])
    assert v.shape == (3, 256) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert v[0] @ v[1] > v[0] @ v[2] + 0.1
    assert np.array_equal(v, model.embed(["users asked to sign in repeatedly",
                                          "people have to log in again and again", "disk is full on the node"]))


def test_committed_embedding_results_are_reproducible(committed, data_dir, tmp_path):
    pytest.importorskip("wordllama")
    platform = json.loads((REPO / "results" / "results.json").read_text(encoding="utf-8"))["meta"]["platform"]
    reason = reason_to_skip(platform)                   # runs where the results were checked to reproduce
    if reason:
        pytest.skip(reason)
    assert committed["meta"]["model"] == SHIPPED_MODEL
    fresh = json.loads(json.dumps(run_dense(data_dir, tmp_path, backend="wordllama", cache_dir=None)))
    for method, by_corpus in committed["retrieval"].items():
        for corpus, metrics in by_corpus.items():
            assert fresh["retrieval"][method][corpus]["hit@1"] == pytest.approx(metrics["hit@1"], abs=1e-9)
            assert fresh["retrieval"][method][corpus]["mrr"] == pytest.approx(metrics["mrr"], abs=1e-9)
    assert fresh["recurrence"] == committed["recurrence"]
    assert (fresh["paired_vs_tfidf"]["dense"]["past_incidents"]
            == committed["paired_vs_tfidf"]["dense"]["past_incidents"])
    for corpus in ("past_incidents", "guides"):
        assert fresh["thin_queries"][corpus]["dense"]["hit@1"] == pytest.approx(
            committed["thin_queries"][corpus]["dense"]["hit@1"], abs=1e-9)
