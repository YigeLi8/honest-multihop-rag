"""No search: every chunk of the question's pool, in the pool's own order.

retrieval.method: pool is the control for what a search is worth when the
pool is small enough to read whole (docs/plan.md, Stage 6b, "the whole
pool"): about 42 sentences on hotpot and 32 on 2wiki. Under multihop_ircot
with max_hops: 1 nothing is asked of the loop, and the answer read every run
shares gets all of it. top_k is not applied.
"""
from src.types import RetrievedChunk


class PoolRetriever:
    def __init__(self, cfg):
        self.chunks = []

    def index(self, chunks, texts=None, cache=None):
        self.chunks = list(chunks)

    def retrieve(self, query, top_k):
        return [RetrievedChunk(chunk=c, score=0.0, rank=r + 1) for r, c in enumerate(self.chunks)]
