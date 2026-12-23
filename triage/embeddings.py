"""Pre-trained text embeddings behind one small interface.

WHAT AN EMBEDDING IS
    An embedding model turns a text into a list of numbers (a vector) so that texts with
    similar meaning get vectors that point in a similar direction. "Similar direction" is
    measured with cosine similarity: the dot product of two vectors of length 1. Search then
    becomes geometry: embed the query, find the stored vectors closest to it.

WHY IT IS DIFFERENT FROM BM25 AND TF-IDF
    Lexical methods match words. "sign in" and "log in" share one word, so they look only
    half related. An embedding model has seen both phrases used in the same contexts during
    its training and places them near each other. The price is the opposite weakness: an
    identifier such as kid-3800 is not a word the model learned. It is cut into several
    small pieces and ends up looking like every other identifier (see docs/CONCEPTS.md).

HOW THIS DIFFERS FROM LSA IN retrieval.py
    LSA learns its vectors from the 480 incidents in this repository and nothing else. The
    models here were trained on very large text collections before this project existed.
    That is what "pre-trained" means, and it is why they can relate two phrasings that never
    occur together in our data.

THE THREE BACKENDS
    wordllama  A 16 MB static model that ships inside its Python package. "Static" means
               one fixed vector per token, averaged over the text; the vector of a word
               does not depend on its neighbours. Runs anywhere, no download, no key.
               This is the backend the numbers in results/embeddings.json come from.
               Runs with the other two write result files named after their model.
    fastembed  Transformer sentence encoders (for example BAAI/bge-small-en-v1.5) run on
               the CPU with ONNX. "Contextual": the vector of a word depends on the whole
               sentence. Downloads the model on first use. Also provides a cross-encoder
               for re-ranking.
    openai     An embedding model behind the OpenAI or Azure OpenAI API. Needs a key.

    Only wordllama has been run against its real model. The openai backend is tested
    against a stand-in for the API (batching, caching, and repeated calls over a real
    local connection). The fastembed backend was written against the installed
    library's interface and is covered by tests that use a fake model; the build machine
    could not download a model.

Everything downstream (DenseIndex, the experiments) only sees the Embedder interface, so
switching backend is one command-line flag.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from .retrieval import _Index, _unit_rows

DEFAULT_CACHE_DIR = ".cache/embeddings"
DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_CROSS_ENCODER = "Xenova/ms-marco-MiniLM-L-6-v2"
BACKENDS = ("wordllama", "fastembed", "openai")


class Embedder(Protocol):
    """Anything that turns texts into unit-length vectors, one row per text."""
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class CrossEncoder(Protocol):
    """Anything that scores (query, document) pairs by reading both texts together.

    An embedding model (a "bi-encoder") reads the query and the document separately and
    compares two vectors. A cross-encoder reads them as one input, so every word of the
    query can attend to every word of the document. That is more accurate and far slower:
    it cannot precompute anything, so it is only used to re-rank a short candidate list.
    """
    name: str

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray: ...


# --- backends -----------------------------------------------------------------------------
class WordLlamaEmbedder:
    """Static embeddings from the `wordllama` package (default 256-dimensional model)."""
    name = "wordllama-l2-supercat-256"

    def __init__(self):
        import wordllama
        from wordllama import WordLlama

        logging.getLogger("wordllama").setLevel(logging.WARNING)
        package = Path(wordllama.__file__).parent
        try:
            # The weights and the tokenizer ship inside the package. Pointing the cache at
            # the package directory makes the loader find both without any download.
            self.model = WordLlama.load(cache_dir=package, disable_download=True)
        except FileNotFoundError:
            self.model = WordLlama.load()        # a packaging layout that needs the download

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.model.embed(list(texts), norm=True), dtype=np.float32)


def _load_fastembed(model_class, model: str):
    """Load a fastembed model. It is downloaded on first use, which is the step that fails
    behind a proxy or with a mistyped name; say so in one line instead of a traceback."""
    from .agent import ConfigurationError

    try:
        return model_class(model_name=model)
    except Exception as exc:
        raise ConfigurationError(f"fastembed could not load the model {model!r} ({type(exc).__name__}: {exc}). "
                                 "Check the model name and that this machine can download it.") from exc


class FastEmbedEmbedder:
    """A transformer sentence encoder through `fastembed` (ONNX runtime, CPU)."""

    def __init__(self, model: str | None = None):
        from fastembed import TextEmbedding

        model = model or DEFAULT_FASTEMBED_MODEL
        self.name = f"fastembed:{model}"
        self.model = _load_fastembed(TextEmbedding, model)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        # fastembed yields one vector per document; normalise so a dot product is a cosine.
        return _unit_rows(np.asarray(list(self.model.embed(list(texts))), dtype=np.float32))


class FastEmbedCrossEncoder:
    """A cross-encoder re-ranker through `fastembed`."""

    def __init__(self, model: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        model = model or DEFAULT_CROSS_ENCODER
        self.name = f"fastembed:{model}"
        self.model = _load_fastembed(TextCrossEncoder, model)

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:
        return np.asarray(list(self.model.rerank(query, list(documents))), dtype=float)


class OpenAIEmbedder:
    """An embedding model behind the OpenAI or Azure OpenAI API, via Semantic Kernel.

    Reads the same .env as the agent, plus one more name:
      OpenAI        OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL_ID
      Azure OpenAI  AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY,
                    AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME
    Every call costs money, which is why make_embedder wraps this in a disk cache.
    """

    def __init__(self, model: str | None = None, batch_size: int = 100, service=None):
        self.batch_size = batch_size
        # One event loop for the whole life of the embedder. The API client keeps its
        # network connections open between calls, and a connection belongs to the loop it
        # was opened on. asyncio.run() would start and close a new loop on every call, and
        # the second call would then reuse a connection whose loop is gone ("Event loop is
        # closed"). A stand-in service that opens no connections does not show this; a test
        # over real local sockets does.
        self._loop = asyncio.new_event_loop()
        if service is not None:                              # tests pass a stand-in service
            self.service, self.name = service, f"openai:{model or 'test'}"
            return
        from semantic_kernel.connectors.ai.open_ai import AzureTextEmbedding, OpenAITextEmbedding

        from .agent import ConfigurationError
        from .cli import load_env

        load_env()
        if os.environ.get("AZURE_OPENAI_ENDPOINT"):
            model = model or os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME")
            if not model or not os.environ.get("AZURE_OPENAI_API_KEY"):
                raise ConfigurationError("Azure OpenAI embeddings need AZURE_OPENAI_API_KEY and "
                                         "AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME (see .env.example).")
            self.service = AzureTextEmbedding(
                deployment_name=model, endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_key=os.environ["AZURE_OPENAI_API_KEY"],
                api_version=os.environ.get("AZURE_OPENAI_API_VERSION") or None)
            self.name = f"azure-openai:{model}"
        else:
            model = model or os.environ.get("OPENAI_EMBEDDING_MODEL_ID")
            if not model or not os.environ.get("OPENAI_API_KEY"):
                raise ConfigurationError("OpenAI embeddings need OPENAI_API_KEY and "
                                         "OPENAI_EMBEDDING_MODEL_ID (see .env.example).")
            self.service = OpenAITextEmbedding(ai_model_id=model, api_key=os.environ["OPENAI_API_KEY"])
            self.name = f"openai:{model}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)

        async def run() -> list[np.ndarray]:
            # Send the texts in batches: one request per text would be slow, one request
            # for everything can exceed the API's input limit.
            return [np.asarray(await self.service.generate_embeddings(texts[i:i + self.batch_size]))
                    for i in range(0, len(texts), self.batch_size)]

        return _unit_rows(np.vstack(self._loop.run_until_complete(run())).astype(np.float32))

    def close(self) -> None:
        """Close the API connections and the event loop. Calling it twice is harmless."""
        if self._loop.is_closed():
            return
        client = getattr(self.service, "client", None)       # the stand-in services of the tests have none
        if client is not None:
            self._loop.run_until_complete(client.close())
        self._loop.close()


class CachedEmbedder:
    """Wraps an embedder and remembers every vector on disk.

    The same text always gets the same vector, so there is no reason to compute it twice.
    For a paid API this is the difference between paying once and paying on every run; for
    a local model it is only speed. The cache key is a hash of the text; the file is named
    after the model, so two models never share vectors.
    """

    def __init__(self, inner: Embedder, cache_dir: str | Path = DEFAULT_CACHE_DIR):
        self.inner, self.name = inner, inner.name
        self.path = Path(cache_dir) / (re.sub(r"[^A-Za-z0-9._-]+", "_", inner.name) + ".npz")
        self.vectors: dict[str, np.ndarray] = {}
        self.hits = self.misses = 0                      # counted per text, for the tests and the trace
        if self.path.exists():
            stored = np.load(self.path)
            self.vectors = dict(zip(stored["keys"].tolist(), stored["vectors"]))

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        keys = [self.key(t) for t in texts]
        missing = {k: t for k, t in zip(keys, texts) if k not in self.vectors}     # de-duplicated
        self.misses += len(missing)
        self.hits += len(keys) - len(missing)
        if missing:
            for k, vector in zip(missing, self.inner.embed(list(missing.values()))):
                self.vectors[k] = vector
            self.path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.path, keys=np.array(list(self.vectors)),
                                vectors=np.vstack(list(self.vectors.values())))
        return np.vstack([self.vectors[k] for k in keys])

    def close(self) -> None:
        """Release whatever the wrapped embedder holds open (only the API backend holds anything)."""
        close = getattr(self.inner, "close", None)
        if close:
            close()


class DenseIndex(_Index):
    """Exact nearest-neighbour search over embeddings: one dot product per stored vector.

    This is what a vector database does when it is told to search exactly. Approximate
    indexes (triage/ann.py) exist because this loop gets too slow for millions of vectors.
    """
    name = "dense"

    def __init__(self, texts: Sequence[str], embedder: Embedder):
        self.embedder = embedder
        self.docs = embedder.embed(list(texts))          # shape: (number of documents, dimensions)
        self.n = len(self.docs)
        self.dim = self.docs.shape[1]

    def embed(self, query: str) -> np.ndarray:
        return self.embedder.embed([query])[0]

    def scores(self, query: str) -> np.ndarray:
        return self.docs @ self.embed(query)             # cosine similarity, because rows are unit length


def make_embedder(backend: str = "wordllama", model: str | None = None,
                  cache_dir: str | Path | None = DEFAULT_CACHE_DIR) -> Embedder:
    """Build the embedder for a backend name. API backends are always cached on disk."""
    if backend == "wordllama":
        embedder: Embedder = WordLlamaEmbedder()
    elif backend == "fastembed":
        embedder = FastEmbedEmbedder(model)
    elif backend == "openai":
        embedder = OpenAIEmbedder(model)
    else:
        raise ValueError(f"unknown embedding backend {backend!r}; choose from {list(BACKENDS)}")
    return CachedEmbedder(embedder, cache_dir) if cache_dir else embedder


def make_cross_encoder(backend: str, model: str | None = None) -> CrossEncoder | None:
    """A cross-encoder for the backend, or None if the backend has none."""
    return FastEmbedCrossEncoder(model) if backend == "fastembed" else None
