"""Dense retrieval: BGE via sentence-transformers, flat faiss index.

The per-question candidate sets are small (tens of sentences) so a flat
inner-product index is plenty, and it still is for one corpus of 270k
sentences (retrieval.corpus), where only the embedding takes long.
Embeddings are normalized, so IP = cosine.
"""
import numpy as np

from src.types import RetrievedChunk

from .corpus import cached_embeddings


class DenseRetriever:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None      # lazy, BGE takes a moment to load
        self.faiss_index = None
        self.chunks = []

    def _load_model(self):
        import torch
        from sentence_transformers import SentenceTransformer
        d = self.cfg.retrieval.dense
        device = d.device
        if device == "mps" and not torch.backends.mps.is_available():
            print("mps not available, using cpu")
            device = "cpu"
        self.model = SentenceTransformer(d.model, device=device)

    def _encode(self, texts):
        if self.model is None:
            self._load_model()
        d = self.cfg.retrieval.dense
        emb = self.model.encode(texts, batch_size=d.batch_size,
                                normalize_embeddings=d.normalize,
                                convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)

    def index(self, chunks, texts=None, cache=None):
        """texts: what is embedded in place of the chunks' own text. cache:
        the .npy that keeps the embeddings (a corpus; src/retrieval/corpus.py)."""
        self.chunks = list(chunks)
        texts = texts or [c.text for c in self.chunks]
        # faiss searches an index as large as a corpus in parallel, which the few
        # sentences of a pool never were. On macOS faiss and torch each bring an
        # OpenMP of their own, and the one loaded second hangs or crashes once it
        # starts threads. So with a corpus the encoder is loaded first, also when
        # the embeddings are only read, and faiss gets one thread.
        if cache:
            emb = cached_embeddings(cache, [c.chunk_id for c in self.chunks], texts, self._encode)
            if self.model is None:
                self._load_model()
        import faiss
        if cache:
            faiss.omp_set_num_threads(1)
        else:
            emb = self._encode(texts)
        self.faiss_index = faiss.IndexFlatIP(emb.shape[1])
        self.faiss_index.add(emb)

    def retrieve(self, query, top_k):
        k = min(top_k, len(self.chunks))
        scores, ids = self.faiss_index.search(self._encode([query]), k)
        return [RetrievedChunk(chunk=self.chunks[i], score=float(s), rank=r + 1)
                for r, (i, s) in enumerate(zip(ids[0], scores[0]))]
