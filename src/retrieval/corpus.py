"""One corpus for every question (retrieval.corpus; docs/plan.md, N3).

The retriever of the run is indexed once over the file data/corpus.py writes
and answers every question's searches from it. The three retrievers are the
ones a question's own pool is searched with; only what they are indexed on
changes.

The bm25 index takes seconds and is made again by every process. The dense
embeddings take about 11 minutes on 6 CPU threads, so they are kept in an
.npy beside the corpus file, one per model and index form.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from src.types import Chunk

BLOCK = 20000     # sentences embedded between two progress lines


def load_corpus(path):
    with open(path) as f:
        return [Chunk(**json.loads(line)) for line in f]


def index_texts(chunks, titles):
    """What is indexed for each chunk: its text, or "title. text" under
    retrieval.index_titles. Hits are the chunks themselves either way, so a
    title in the index never reaches a prompt."""
    return [f"{c.title}. {c.text.strip()}" if titles else c.text for c in chunks]


def cache_path(corpus, model, titles):
    """Beside the corpus file itself: links are followed, so a checkout that
    only links the corpus finds its embeddings too."""
    p = Path(corpus).resolve()
    return p.with_name(f"{p.stem}.{model.replace('/', '_')}{'.titles' if titles else ''}.npy")


def fingerprint(ids, texts):
    """md5 of the chunk ids and what is embedded for each, in order."""
    h = hashlib.md5()
    for i, t in zip(ids, texts):
        h.update(json.dumps([i, t]).encode())
    return h.hexdigest()


def cached_embeddings(path, ids, texts, encode):
    """encode(texts), a float32 row per text, kept in path.

    The .npy holds the matrix and, after it, the md5 of the ids and texts it
    was made from: one file, so the two cannot come apart. Another row count
    or another md5 and the matrix is made and written again. Which device made
    it is not checked: the CPU's embeddings differ from MPS's by tiny amounts,
    and every system that is compared reads the same file."""
    path, md5 = Path(path), fingerprint(ids, texts)
    if path.exists():
        with open(path, "rb") as f:
            emb, made_from = np.load(f), str(np.load(f))
        if len(emb) == len(texts) and made_from == md5:
            return emb
        print(f"{path.name}: made from other texts, embedding again", flush=True)
    parts = []
    for i in range(0, len(texts), BLOCK):
        parts.append(encode(texts[i:i + BLOCK]))
        print(f"{path.name}: {min(i + BLOCK, len(texts))}/{len(texts)} embedded", flush=True)
    emb = np.concatenate(parts).astype(np.float32)
    tmp = path.with_name(path.name + ".tmp")    # a stopped run leaves no half-written cache
    with open(tmp, "wb") as f:
        np.save(f, emb)
        np.save(f, np.array(md5))
    tmp.replace(path)
    return emb


def index_corpus(retriever, cfg):
    """Index the retriever over the whole of cfg.retrieval.corpus; returns
    the number of sentences."""
    r = cfg.retrieval
    chunks = load_corpus(r.corpus)
    retriever.index(chunks, index_texts(chunks, r.index_titles),
                    cache_path(r.corpus, r.dense.model, r.index_titles))
    return len(chunks)
