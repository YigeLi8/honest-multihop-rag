"""Checks that don't need the real data or models.

Run from the repo root: python -m tests.test_basic (or pytest).
"""
from pathlib import Path

from data.prepare_hotpotqa import build_record
from src.eval.gold_mapping import map_facts
from src.retrieval.hybrid import HybridRetriever, minmax
from src.types import Chunk, RetrievedChunk

RAW = {
    "_id": "q1",
    "question": "Which university did the author of Book X attend?",
    "answer": "Some University",
    "type": "bridge",
    "level": "medium",
    "supporting_facts": [["Book X", 0], ["Author Y", 1], ["Author Y", 9]],
    "context": [
        ["Book X", ["Book X was written by Author Y.", "It sold well."]],
        ["Author Y", ["Author Y is a writer.", "They attended Some University."]],
        ["Distractor", ["Nothing to see here."]],
    ],
}


def test_map_facts():
    sents = {t: s for t, s in RAW["context"]}
    mapped, unmapped = map_facts([(t, i) for t, i in RAW["supporting_facts"]], sents)
    assert mapped == ["Book X::0", "Author Y::1"]
    assert unmapped == [("Author Y", 9)]   # index past the paragraph end


def test_build_record():
    rec, unmapped = build_record(RAW)
    assert rec["id"] == "q1" and rec["hops"] == 2
    assert len(rec["chunks"]) == 5
    assert rec["chunks"][0]["chunk_id"] == "Book X::0"
    assert rec["gold_chunk_ids"] == ["Book X::0", "Author Y::1"]
    assert len(unmapped) == 1


def test_minmax():
    assert minmax([2.0, 4.0, 3.0]) == [0.0, 1.0, 0.5]
    assert minmax([5.0, 5.0]) == [1.0, 1.0]


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits

    def retrieve(self, query, top_k):
        return self.hits[:top_k]


def _hit(cid, score, rank):
    return RetrievedChunk(chunk=Chunk(chunk_id=cid, text=cid), score=score, rank=rank)


def test_hybrid_fusion():
    h = HybridRetriever.__new__(HybridRetriever)

    class Cfg:
        pass
    h.cfg = Cfg(); h.cfg.retrieval = Cfg(); h.cfg.retrieval.hybrid = Cfg()
    h.cfg.retrieval.hybrid.alpha = 0.5
    h.bm25 = FakeRetriever([_hit("a", 10.0, 1), _hit("b", 5.0, 2), _hit("c", 0.0, 3)])
    h.dense = FakeRetriever([_hit("b", 0.9, 1), _hit("a", 0.8, 2), _hit("d", 0.1, 3)])

    out = h.retrieve("q", 3)
    # a: 0.5*1.0 + 0.5*0.875, b: 0.5*0.5 + 0.5*1.0, c and d both minmax to 0
    assert [r.chunk.chunk_id for r in out[:2]] == ["a", "b"]
    assert len(out) == 3 and [r.rank for r in out] == [1, 2, 3]


def _para_record(qid, paras, gold, question="q", answer="a"):
    """A processed record with paras = [(title, [sentence, ...]), ...]."""
    return {"id": qid, "question": question, "answer": answer, "gold_chunk_ids": gold,
            "chunks": [{"chunk_id": f"{t}::{i}", "title": t, "sent_idx": i, "text": s}
                       for t, sents in paras for i, s in enumerate(sents)]}


def test_corpus_builder():
    """data.corpus: one line per chunk id in the order first met, the first
    text kept, and the counts that say whether that was safe."""
    import json
    import tempfile
    from data import corpus
    from src.retrieval.corpus import load_corpus
    records = [
        _para_record("q1", [("Ed Wood", ["Ed Wood is a film.", " It is from 1994."]),
                            ("Lyon", ["Lyon is a city."])], ["Ed Wood::0"]),
        # Lyon with a no-break space, and a reworded Ed Wood with a sentence more
        _para_record("q2", [("Lyon", ["Lyon is a\xa0city."]),
                            ("Ed Wood", ["Ed Wood is a movie.", " It is from 1994.", " More."])],
                     ["Lyon::0"]),
        _para_record("q3", [("Ed Wood", ["Ed Wood is a film."])], ["Ed Wood::0"]),
    ]
    chunks, n = corpus.build(records)
    assert [c["chunk_id"] for c in chunks] == ["Ed Wood::0", "Ed Wood::1", "Lyon::0", "Ed Wood::2"]
    assert chunks[0]["text"] == "Ed Wood is a film." and chunks[2]["text"] == "Lyon is a city."
    assert set(chunks[0]) == {"chunk_id", "title", "sent_idx", "text"}       # no word of gold
    assert (n["questions"], n["pooled"], n["paragraphs"], n["sentences"]) == (3, 8, 2, 4)
    assert (n["other"], n["reworded"]) == (2, 1)                # Lyon::0 by spacing, Ed Wood::0
    assert (n["gold_other"], n["gold_reworded"]) == (1, 0)      # q2's Lyon::0
    assert n["mixed"] == 1                                      # Ed Wood has a sentence of q2's
    with tempfile.TemporaryDirectory() as d:
        data, out = Path(d) / "dev.jsonl", Path(d) / "corpus.jsonl"
        data.write_text("".join(json.dumps(r) + "\n" for r in records))
        corpus.main(["--data", str(data), "--out", str(out)])
        assert [vars(c) for c in load_corpus(out)] == chunks


def test_corpus_indexed_once():
    """retrieval.corpus: the retriever is indexed over the corpus when the
    pipeline is made and never again. Without it every question's own pool
    is indexed, with that call alone, as before the setting was there."""
    import json
    import tempfile
    from src.config import BASE, load_config
    from src.eval.run_qa import score_row
    from src.memory.features import compute_features
    from src.pipeline import multihop
    from src.types import example_from_json

    class Recorder:
        def __init__(self):
            self.calls = []

        def index(self, *args):
            self.calls.append(args)

        def retrieve(self, query, k):
            return [RetrievedChunk(chunk=c, score=1.0, rank=i + 1)
                    for i, c in enumerate(self.calls[-1][0][:k])]

    records = [_para_record("q1", [("Ed Wood", ["Ed Wood is a film.", " It is from 1994."])], ["Ed Wood::1"]),
               _para_record("q2", [("Lyon", ["Lyon is a city."])], ["Lyon::0"])]
    exs = [example_from_json(r) for r in records]

    def run(cfg):
        r = Recorder()
        real, multihop.get_retriever = multihop.get_retriever, lambda cfg: r
        try:
            pipe = multihop.MultiHopPipeline(cfg)
        finally:
            multihop.get_retriever = real
        made = len(r.calls)
        return r, made, [pipe.run_example(ex) for ex in exs]

    r, made, res = run(load_config(BASE))
    assert made == 0 and r.calls == [(exs[0].chunks,), (exs[1].chunks,)]
    assert [h.chunk.chunk_id for h in res[1].hops[0].retrieved] == ["Lyon::0"]

    cfg = load_config(BASE)                  # titles in a pool's own index
    cfg.retrieval.index_titles = True
    r, made, res = run(cfg)
    assert made == 0 and [c[0] for c in r.calls] == [ex.chunks for ex in exs]
    assert [c[1:] for c in r.calls] == [(["Ed Wood. Ed Wood is a film.", "Ed Wood. It is from 1994."],),
                                        (["Lyon. Lyon is a city."],)]
    assert [h.chunk for h in res[0].hops[0].retrieved] == exs[0].chunks     # shown as they stand

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "corpus_x.jsonl"
        path.write_text("".join(json.dumps(c) + "\n" for rec in records for c in rec["chunks"]))
        for titles, texts in ((False, ["Ed Wood is a film.", " It is from 1994.", "Lyon is a city."]),
                              (True, ["Ed Wood. Ed Wood is a film.", "Ed Wood. It is from 1994.",
                                      "Lyon. Lyon is a city."])):
            cfg = load_config(BASE)
            cfg.retrieval.corpus, cfg.retrieval.index_titles = str(path), titles
            r, made, res = run(cfg)
            assert made == 1 and len(r.calls) == 1
            assert r.calls[0][0] == exs[0].chunks + exs[1].chunks and r.calls[0][1] == texts
            assert r.calls[0][2].parent == path.resolve().parent       # the embeddings' file
        # both questions got all three sentences, as they stand in the pools
        for ex, out in zip(exs, res):
            hits = out.hops[0].retrieved
            assert [h.chunk for h in hits] == exs[0].chunks + exs[1].chunks
            row = score_row(ex, out)
            assert row["retrieval_correct"] == 1 and row["n_context"] == 3
            # hits from outside the question's pool; the pool features stay the pool's
            f = compute_features(ex.question, hits, ex.chunks, 0, ex.question)
            assert f["n_hits"] == 3 and f["n_pool_chunks"] == len(ex.chunks)
        cfg.memory.enabled = True            # its log ranks a question's own pool
        try:
            run(cfg)
            raise AssertionError("memory logging over a corpus must stop")
        except ValueError:
            pass


def test_index_texts():
    """A title in the index finds the sentence; the hit is the sentence alone."""
    from src.retrieval.bm25 import Bm25Retriever
    from src.retrieval.corpus import index_texts
    chunks = [Chunk("Ed Wood::1", " It is from 1994.", "Ed Wood", 1),
              Chunk("Lyon::0", "Lyon is a city.", "Lyon", 0),
              Chunk("Rhone::0", "The Rhone is a river.", "Rhone", 0)]
    assert index_texts(chunks, False) == [c.text for c in chunks]
    r = Bm25Retriever(None)
    r.index(chunks)
    assert r.retrieve("Ed Wood", 1)[0].score == 0.0
    r.index(chunks, index_texts(chunks, True))
    top = r.retrieve("Ed Wood", 1)[0]
    assert top.score > 0 and top.chunk == chunks[0]


def test_embedding_cache():
    """The corpus's .npy is read when it was made from the same ids and texts,
    and made again when anything about them differs."""
    import os
    import tempfile
    import numpy as np
    from src.retrieval import corpus
    made = []

    def encode(texts):
        made.append(len(texts))
        return np.array([[len(t), t.count("a")] for t in texts], dtype=np.float64)
    ids, texts = ["A::0", "A::1", "B::0"], ["a man", "a plan", "Panama"]
    block, corpus.BLOCK = corpus.BLOCK, 2
    try:
        with tempfile.TemporaryDirectory() as d:
            p = corpus.cache_path(Path(d) / "corpus_x.jsonl", "BAAI/bge-small-en-v1.5", False)
            assert p.name == "corpus_x.BAAI_bge-small-en-v1.5.npy"
            assert corpus.cache_path(Path(d) / "corpus_x.jsonl", "m", True).name == "corpus_x.m.titles.npy"
            first = corpus.cached_embeddings(p, ids, texts, encode)
            assert made == [2, 1] and first.dtype == np.float32 and first.tolist() == [[5, 2], [6, 2], [6, 3]]
            assert np.array_equal(corpus.cached_embeddings(p, ids, texts, encode), first)
            assert made == [2, 1]                                  # read, not made
            assert np.array_equal(np.load(p), first)               # an .npy like any other
            assert os.listdir(d) == [p.name]
            stale = [(ids, ["a man", "a plan", "Panamas"]),        # a text
                     (["A::0", "A::1", "C::0"], texts),            # an id
                     (ids[::-1], texts[::-1]),                     # the order
                     (ids[:2], texts[:2])]                         # the number of rows
            for i, t in stale:
                n = len(made)
                got = corpus.cached_embeddings(p, i, t, encode)
                assert len(made) > n and np.array_equal(got, encode(t).astype(np.float32))
                n = len(made)
                corpus.cached_embeddings(p, i, t, encode)          # written over the stale one
                assert len(made) == n
            # a checkout that only links the corpus file reads the same cache
            other = Path(d) / "checkout"
            other.mkdir()
            (Path(d) / "corpus_x.jsonl").write_text("")
            os.symlink(Path(d) / "corpus_x.jsonl", other / "corpus_x.jsonl")
            assert corpus.cache_path(other / "corpus_x.jsonl", "BAAI/bge-small-en-v1.5", False) == p.resolve()
    finally:
        corpus.BLOCK = block


def test_dense_over_a_corpus():
    """With a cache the encoder is there before faiss is used and faiss gets
    one thread, also when the embeddings are only read: the other way round
    a run over the corpus hangs on macOS. A pool is indexed as before."""
    import sys
    import tempfile
    from types import ModuleType
    import numpy as np
    from src.config import BASE, load_config
    from src.retrieval.dense import DenseRetriever
    log = []

    class FlatIP:
        def __init__(self, dim):
            log.append("index")

        def add(self, emb):
            self.emb = emb

        def search(self, q, k):
            s = q @ self.emb.T
            ids = np.argsort(-s, axis=1)[:, :k]
            return np.take_along_axis(s, ids, axis=1), ids

    class Encoder:
        def encode(self, texts, **kw):
            log.append(f"encode {len(texts)}")
            return np.array([["Lyon" in t, "wood" in t.lower()] for t in texts], dtype=np.float32)

    class Dense(DenseRetriever):
        def _load_model(self):
            log.append("encoder")
            self.model = Encoder()

    faiss = ModuleType("faiss")
    faiss.IndexFlatIP, faiss.omp_set_num_threads = FlatIP, lambda n: log.append(f"threads {n}")
    chunks = [Chunk("Ed Wood::1", " It is from 1994.", "Ed Wood", 1),
              Chunk("Lyon::0", "Lyon is a city.", "Lyon", 0)]
    real = sys.modules.get("faiss")
    sys.modules["faiss"] = faiss
    try:
        with tempfile.TemporaryDirectory() as d:
            for cache, want in ((None, ["encoder", "encode 2", "index"]),
                                (Path(d) / "c.npy", ["encoder", "encode 2", "threads 1", "index"]),
                                (Path(d) / "c.npy", ["encoder", "threads 1", "index"])):    # read
                log.clear()
                r = Dense(load_config(BASE))
                r.index(chunks, ["Ed Wood. It is from 1994.", "Lyon. Lyon is a city."], cache)
                assert log == want
                assert r.retrieve("the film Ed Wood", 1)[0].chunk == chunks[0]
    finally:
        if real is None:
            del sys.modules["faiss"]
        else:
            sys.modules["faiss"] = real


def test_losses_over_a_corpus():
    """agent_losses --corpus: a sentence of another question's paragraph has
    its text from the corpus file. Without the option such a run stops the
    table rather than being counted as never retrieved."""
    import csv
    import json
    import tempfile
    from src.eval import agent_losses as al
    own = _para_record("q1", [("Ann", ["Ann was born there."])], ["Ann::0"], answer="Lyon")
    other = _para_record("q2", [("Bob", ["Bob and Ann are both from Lyon."])], ["Bob::0"], answer="yes")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "dev.jsonl").write_text(json.dumps(own) + "\n" + json.dumps(other) + "\n")
        (d / "corpus.jsonl").write_text(
            "".join(json.dumps(c) + "\n" for c in own["chunks"] + other["chunks"]))
        (d / "r_qa.csv").write_text("id,qtype,answer_gold,answer_pred,em,f1\nq1,bridge,Lyon,Paris,0.0,0.0\n")
        (d / "r_trace.jsonl").write_text(json.dumps(
            {"id": "q1", "hops": [{"hop": 0, "query": "q", "retrieved": ["Ann::0", "Bob::0"]}],
             "notebook": ["Ann::0"], "steps": []}) + "\n")
        plain = al.load_gold(d / "dev.jsonl", ["q1"])
        assert plain == {"q1": (["Lyon"], {"Ann::0": "Ann was born there."})}
        golds, texts = al.load_gold(d / "dev.jsonl", ["q1"], d / "corpus.jsonl")["q1"]
        assert golds == ["Lyon"] and texts["Bob::0"] == "Bob and Ann are both from Lyon."
        assert texts["Ann::0"] == "Ann was born there." and "Eve::0" not in texts
        args = ["--runs", "r", "--out", "t", "--data", str(d / "dev.jsonl"), "--results", str(d)]
        al.main(args + ["--corpus", str(d / "corpus.jsonl")])
        with open(d / "t_losses.csv") as f:
            (row,) = csv.DictReader(f)
        assert [row[p] for p in al.PLACES] == ["0", "1", "0", "0"]     # dropped: Bob::0 was not kept
        try:
            al.main(args)
            raise AssertionError("a corpus run without its corpus must stop")
        except SystemExit:
            pass


def test_corpus_configs():
    """Each corpus config is the one it copies plus the corpus and a run name
    of its own, with the same corpus and index form in all three."""
    from src.config import as_dict, load_config
    configs = Path(__file__).resolve().parent.parent / "configs"

    def parts(name):
        cfg = as_dict(load_config(configs / f"{name}.yaml"))
        corpus = cfg["retrieval"].pop("corpus"), cfg["retrieval"].pop("index_titles")
        return cfg.pop("run")["name"], corpus, cfg
    run, corpus, single = parts("hybrid_corpus")
    assert run == "hybrid_corpus_hotpot_explore" and corpus[0] is not None
    for name in ("hybrid_guard_titles_unsup", "orchestrator_guard_wide_unsup_keepans_thin"):
        pool_run, none, pool_cfg = parts(name)
        corpus_run, same, cfg = parts(name + "_corpus")
        assert none == (None, False) and same == corpus and cfg == pool_cfg
        assert corpus_run == pool_run.replace("_hotpot_explore", "_corpus_hotpot_explore") != pool_run
        ititles_run, ititles, cfg = parts(name + "_ititles")       # N4: the pool, titles indexed
        assert ititles == (None, True) and cfg == pool_cfg
        assert ititles_run == pool_run.replace("_hotpot_explore", "_ititles_hotpot_explore")
    ircot = parts("hybrid_guard_titles_unsup_corpus")[2]       # one search, read as ircot reads
    assert (single["pipeline"].pop("mode"), ircot["pipeline"].pop("mode")) == ("single_hop", "multihop_ircot")
    assert single == ircot


def test_corpus_recall():
    from src.eval.corpus_recall import recall_row
    from src.types import Example
    exs = [Example(id="a", question="", answer="", hops=2, gold_chunk_ids=["X::0", "X::1", "Y::2"]),
           Example(id="b", question="", answer="", hops=2, gold_chunk_ids=["Z::0", "W::0"])]
    # a: one of its three gold sentences and a neighbour of another, both gold paragraphs
    # touched; b: everything
    row = recall_row(exs, [["X::0", "Y::0", "Q::0"], ["W::0", "Z::0"]])
    assert (row["n"], row["all_gold"], row["all_gold_para"]) == (2, 0.5, 1.0)
    assert abs(row["gold_recall"] - (1 / 3 + 1) / 2) < 1e-9
    assert recall_row(exs, [["Y::2"], []]) == {"n": 2, "all_gold": 0.0, "all_gold_para": 0.0,
                                               "gold_recall": 1 / 6}


def test_margin_shift():
    """The arm's lead in one setting minus its lead in the other, question by
    question, the four scores of a question kept together."""
    from src.eval.margin_shift import margin_shift
    from src.eval.stats import paired_bootstrap

    def rows(*em):
        return {f"q{k}": {"em": str(float(x))} for k, x in enumerate(em)}
    pool = rows(1, 1, 0, 0, 1), rows(1, 0, 1, 0, 1)           # level: one lost, one won
    corpus = rows(1, 0, 0, 0, 0), rows(1, 0, 1, 0, 1)         # two won
    t = margin_shift(pool, corpus)
    assert (t["n"], t["pool_base"], t["pool_arm"], t["pool_margin"]) == (5, 0.6, 0.6, 0.0)
    assert (t["corpus_base"], t["corpus_arm"], t["corpus_margin"]) == (0.2, 0.6, 0.4)
    assert abs(t["shift"] - 0.4) < 1e-9
    d, lo, hi = paired_bootstrap([0, -1, 1, 0, 0], [0, 0, 1, 0, 1])
    assert (t["shift"], t["shift_lo"], t["shift_hi"]) == (d, lo, hi) and lo <= d <= hi
    assert margin_shift(pool, pool)["shift"] == margin_shift(pool, pool)["shift_hi"] == 0.0
    try:
        margin_shift(pool, (corpus[0], rows(1, 1)))
    except AssertionError:
        pass
    else:
        raise ValueError("runs on other questions must stop")


def test_answer_metrics():
    from src.eval.answer_metrics import em, f1
    assert em("The Beatles", "beatles") == 1.0
    assert em("yes", "no") == 0.0
    assert f1("Barack Obama", "Obama, Barack") == 1.0
    assert f1("yes", "no") == 0.0          # yes/no disagreement zeroes f1
    assert 0.0 < f1("the red car", "red bicycle") < 1.0

def test_capped_containment():
    from src.eval.answer_metrics import CRITERIA, contains, correct_by
    assert contains("Mumbai, Maharashtra", "Mumbai") == 1.0
    assert contains("Kansas Song (We're From Kansas)", "Kansas Song") == 1.0
    assert contains("Boston Logan International Airport", "Logan International Airport") == 1.0
    # a sentence that mentions the answer is not an answer
    assert contains("Edward G. Robinson played Dathan in The Ten Commandments.", "Dathan") == 0.0
    assert contains("Mumbai, Maharashtra", "Mumbai", max_extra=0) == 0.0
    # tokens must be contiguous and in order
    assert contains("Hall of International Boxing Fame", "International Boxing Hall of Fame") == 0.0
    # yes/no is EM only
    assert contains("no, it was yes", "yes") == 0.0 and contains("Yes.", "yes") == 1.0
    assert contains("anything", "") == 0.0 and contains("", "") == 1.0
    assert list(CRITERIA) == ["em", "f1_50", "contain"]
    assert correct_by("Kaiser Ventures", ["Henry J. Kaiser", "Kaiser Ventures"], "em")
    assert correct_by("Barack Obama", ["Obama, Barack"], "f1_50")
    assert not correct_by("Obama", ["Barack Obama"], "contain")   # gold must be inside pred
    assert not correct_by("x", [], "contain")


def test_criteria_ladder():
    import pandas as pd
    from src.eval.criteria import criteria_rows, score_criteria
    df = pd.DataFrame([
        # id, pred, gold, em, f1, retrieval_correct
        ("a", "Mumbai", "Mumbai", 1.0, 1.0, 1),
        ("b", "Mumbai, Maharashtra", "Mumbai", 0.0, 0.6667, 0),   # contain and f1 add it
        ("c", "the red car", "red bicycle", 0.0, 0.4, 0),          # nothing adds it
        ("d", "Dathan played by Robinson in the film", "Dathan", 0.0, 0.25, 1),
        ("e", "alias form", "gold form", 0.0, 0.0, 0),              # only the alias matches
    ], columns=["id", "answer_pred", "answer_gold", "em", "f1", "retrieval_correct"])
    scored = score_criteria(df, aliases={"e": ["alias form"]})
    assert scored["em"].tolist() == [True, False, False, False, False]
    assert scored["f1_50"].tolist() == [True, True, False, False, False]
    assert scored["contain"].tolist() == [True, True, False, False, True]
    rows = {r["criterion"]: r for r in criteria_rows("stub", scored)}
    assert rows["em"]["answer_correct"] == 0.2 and rows["em"]["ans_ok_retr_wrong"] == 0
    assert rows["em"]["vs_em_added"] == 0 and rows["em"]["vs_em_mcnemar_p"] == 1.0
    assert rows["contain"]["ans_ok_retr_wrong"] == 2 and rows["contain"]["illusion_rate"] == 0.4
    assert rows["contain"]["vs_em_added"] == 2 and rows["contain"]["vs_em_dropped"] == 0
    assert rows["contain"]["illusion_share_of_correct"] == round(2 / 3, 4)
    assert rows["f1_50"]["ans_ok_retr_ok"] == 1 and rows["f1_50"]["ans_wrong_retr_ok"] == 1
    assert rows["f1_50"]["illusion_lo"] <= rows["f1_50"]["illusion_rate"] <= rows["f1_50"]["illusion_hi"]


def test_stop_audit():
    import pandas as pd
    from src.eval.stop_audit import answer_chunks, audit_question, first_hops, summary_rows
    from src.types import example_from_json
    ex = example_from_json({
        "id": "q", "question": "Which city is the Red Bridge in?", "answer": "Mumbai",
        "hops": 2, "qtype": "bridge", "level": "hard",
        "chunks": [{"chunk_id": "Red Bridge::0", "title": "Red Bridge", "sent_idx": 0,
                    "text": "The Red Bridge was built by Rao."},
                   {"chunk_id": "Rao::0", "title": "Rao", "sent_idx": 0,
                    "text": "Rao lived in Mumbai."},
                   {"chunk_id": "Other::0", "title": "Other", "sent_idx": 0, "text": "Noise."}],
        "gold_chunk_ids": ["Red Bridge::0", "Rao::0"], "gold_supporting_facts": []})
    assert answer_chunks(ex) == ["Rao::0"]
    yesno = example_from_json({**ex.__dict__, "answer": "yes", "chunks": [], "answer_aliases": []})
    assert answer_chunks(yesno) == []

    def trace(stop, *lists):
        return {"id": "q", "stop_reason": stop,
                "hops": [{"hop": h, "query": "", "retrieved": l} for h, l in enumerate(lists)]}

    # the bridge at hop 0, the answer sentence at hop 1, done after that
    t = trace("done", ["Red Bridge::0", "Other::0"], ["Rao::0"])
    assert first_hops(t, set(ex.gold_chunk_ids)) == {"Red Bridge::0": 0, "Rao::0": 1}
    row = audit_question(ex, t, {"em": 1.0, "retrieval_correct": 1})
    assert row["complete"] == 1 and row["hop_complete"] == 1 and row["complete_at_hop0"] == 0
    assert row["answer_hop"] == 1 and row["premature"] == 0 and row["surplus_hops"] == 0
    assert row["late_gold"] == 1 and row["gold_after_hop0"] == 1
    # done with the answer sentence never retrieved: a premature stop
    row = audit_question(ex, trace("done", ["Red Bridge::0"]), {"em": 1.0, "retrieval_correct": 0})
    assert row["complete"] == 0 and row["premature"] == 1 and row["answer_hop"] == -1
    assert row["n_gold_seen"] == 1 and row["gold_first_hops"] == "Red Bridge::0=0;Rao::0=-1"
    # everything at hop 0, then two more hops to the limit: surplus, not premature
    row = audit_question(ex, trace("max_hops", ["Rao::0", "Red Bridge::0"], ["Other::0"], ["Other::0"]),
                         {"em": 0.0, "retrieval_correct": 1})
    assert row["complete_at_hop0"] == 1 and row["surplus_hops"] == 2 and row["premature"] == 0
    assert row["late_gold"] == 0 and row["model_stop"] == 0

    audit = pd.DataFrame([
        {"run": "r", "stop_reason": "done", "em": 1, "complete": 1, "complete_at_hop0": 1,
         "gold_after_hop0": 0, "premature": 0, "surplus_hops": 0, "late_gold": 0,
         "answer_sentence": 1, "answer_hop": 0, "hops": 1},
        {"run": "r", "stop_reason": "done", "em": 1, "complete": 0, "complete_at_hop0": 0,
         "gold_after_hop0": 0, "premature": 1, "surplus_hops": -1, "late_gold": 0,
         "answer_sentence": 1, "answer_hop": -1, "hops": 1},
        {"run": "r", "stop_reason": "max_hops", "em": 0, "complete": 1, "complete_at_hop0": 1,
         "gold_after_hop0": 0, "premature": 0, "surplus_hops": 2, "late_gold": 0,
         "answer_sentence": 0, "answer_hop": -1, "hops": 3},
    ])
    s = summary_rows(audit).set_index("stop_reason")
    assert s.loc["all"]["n"] == 3 and s.loc["done"]["share"] == round(2 / 3, 4)
    assert s.loc["done"]["premature"] == 0.5 and s.loc["done"]["em_premature"] == 1.0
    assert s.loc["max_hops"]["surplus_mean"] == 2.0 and s.loc["max_hops"]["premature"] == 0.0
    assert s.loc["all"]["answer_never"] == 0.5 and s.loc["all"]["never_complete"] == round(1 / 3, 4)
    assert s.loc["all"]["em_lo"] <= s.loc["all"]["em"] <= s.loc["all"]["em_hi"]


def test_precision_recall():
    from src.eval.per_hop_precision import precision_recall
    p, r = precision_recall(["a", "b", "c", "d"], ["a", "x"])
    assert p == 0.25 and r == 0.5
    assert precision_recall([], ["a"]) == (0.0, 0.0)


def test_decoupling_table():
    from src.eval.decoupling import build_table
    t = build_table([(True, True), (True, False), (True, False),
                     (False, True), (False, False)])
    assert (t.ac_rc, t.ac_rw, t.aw_rc, t.aw_rw) == (1, 2, 1, 1)
    assert t.n == 5 and abs(t.illusion_rate - 0.4) < 1e-9


def test_wilson_ci():
    from src.eval.stats import wilson_ci
    lo, hi = wilson_ci(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = wilson_ci(0, 200)
    assert lo == 0.0 and hi < 0.02


def test_score_hops():
    from src.eval.per_hop_precision import score
    from src.types import Chunk, HopTrace, PipelineResult, RetrievedChunk

    def hit(cid):
        return RetrievedChunk(chunk=Chunk(chunk_id=cid, text=""), score=1.0, rank=1)

    res = PipelineResult(example_id="x", answer="", hops=[
        HopTrace(hop=0, query="q", retrieved=[hit("a"), hit("b")], gold_chunk_ids=["a"]),
        HopTrace(hop=1, query="q2", retrieved=[hit("c")], gold_chunk_ids=["c", "d"]),
    ])
    s = score([res])
    assert s[0]["precision"] == 0.5 and s[0]["recall"] == 1.0
    assert s[1]["recall"] == 0.5 and s[1]["retrieved_mean"] == 1.0
    assert "aligned_recall" not in s[0]

    # ordered gold: the second hop's gold chunk "c" is only seen at hop 1
    from src.types import Example
    ex = Example(id="x", question="q", answer="", hops=2, gold_chunk_ids=["a", "c"],
                 reasoning_path=[{"gold_chunk_id": "a"}, {"gold_chunk_id": "c"}])
    res.hops[0].gold_chunk_ids = ["a", "c"]
    res.hops[1].gold_chunk_ids = ["a", "c"]
    s = score([res], {"x": ex})
    assert s[0]["cumulative_recall"] == 0.5 and s[1]["cumulative_recall"] == 1.0
    assert s[0]["aligned_recall"] == 1.0 and s[1]["aligned_recall"] == 1.0


def test_parse_step():
    from src.pipeline.multihop import parse_step
    assert parse_step("thinking...\nSEARCH: who wrote book x") == (False, "who wrote book x")
    assert parse_step("DONE") == (True, None)
    assert parse_step("ANSWER: yes") == (True, None)     # old marker, still means stop
    assert parse_step("no marker at all") == (False, None)


def test_ircot_loop():
    from src.pipeline.multihop import MultiHopPipeline
    from src.serving.runner_mlx import GenMetrics

    class NS:
        pass
    cfg = NS(); cfg.pipeline = NS(); cfg.retrieval = NS()
    cfg.pipeline.mode = "multihop_ircot"
    cfg.pipeline.max_hops = 3
    cfg.retrieval.top_k = 2

    class FakeIndexRetriever:
        def index(self, chunks):
            pass

        def retrieve(self, query, k):
            cid = "hop2::0" if "university" in query else "hop1::0"
            return [_hit(cid, 1.0, 1)]

    class FakeGen:
        def __init__(self):
            self.calls = 0

        def generate(self, prompt, max_tokens=None):
            self.calls += 1
            m = GenMetrics(tokens_per_s=10.0, ttft_s=0, peak_memory_mb=1.0,
                           completion_tokens=5)
            if self.calls == 1:
                return "SEARCH: which university", m
            if self.calls == 2:
                return "DONE", m
            assert "Answer the question using only the context" in prompt
            return "some university\n", m

    from src.types import Example
    ex = Example(id="q", question="where did the author study", answer="some university",
                 hops=2, gold_chunk_ids=["hop1::0", "hop2::0"])
    p = MultiHopPipeline.__new__(MultiHopPipeline)
    p.cfg = cfg
    p.retriever = FakeIndexRetriever()
    p.reranker = None
    p.generator = FakeGen()

    res = p.run_example(ex)
    assert res.answer == "some university"
    assert len(res.hops) == 2 and res.stop_reason == "done"
    assert res.hops[1].query == "which university"
    got = {rc.chunk.chunk_id for h in res.hops for rc in h.retrieved}
    assert got == {"hop1::0", "hop2::0"}            # both hops contributed
    assert res.reasoning_tokens == 15               # two loop calls + the answer call
    assert p.generator.calls == 3


def test_closed_book():
    from src.pipeline.multihop import MultiHopPipeline
    from src.serving.runner_mlx import GenMetrics
    from src.types import Example

    class NS:
        pass
    cfg = NS(); cfg.pipeline = NS()
    cfg.pipeline.mode = "closed_book"

    class FakeGen:
        def generate(self, prompt, max_tokens=None):
            assert "Context" not in prompt
            return "Paris\nbecause it is the capital", GenMetrics(
                tokens_per_s=10.0, ttft_s=0, peak_memory_mb=1.0, completion_tokens=3)

    p = MultiHopPipeline.__new__(MultiHopPipeline)
    p.cfg = cfg
    p.retriever = None
    p.reranker = None
    p.generator = FakeGen()
    ex = Example(id="q", question="capital of france", answer="Paris", hops=1,
                 gold_chunk_ids=["x::0"])
    res = p.run_example(ex)
    assert res.answer == "Paris"
    assert res.hops[0].retrieved == [] and res.hops[0].gold_chunk_ids == ["x::0"]
    assert res.raw_outputs == ["Paris\nbecause it is the capital"]


def test_compare_read():
    """pipeline.compare_read: the final read of a question that compares."""
    from src.pipeline.multihop import (COMPARE_PROMPT, PROMPT, MultiHopPipeline, compare_answer,
                                       compares)
    from src.serving.runner_mlx import GenMetrics
    from src.types import Example

    for q in ("Which lake is deeper, Tirren or Osmund?", "Are Tirren and Osmund both lakes?",
              "Tirren and Osmund are both lakes?"):
        assert compares(q), q
    for q in ("Where was Ann Lee born?", "Who wrote Orlando?"):
        assert not compares(q), q
    assert compare_answer("T: 9 m\nO: 4 m\nAnswer: Tirren") == "Tirren"
    assert compare_answer("**Answer:** yes") == "yes"
    assert compare_answer("Answer: Tirren\nNo.\nanswer: Osmund \n") == "Osmund"
    assert compare_answer("Tirren is deeper.") == "" == compare_answer("Answer:")

    pool = [Chunk(chunk_id=f"{t}::0", title=t, text=f"{t} is {d} m deep.")
            for t, d in (("Tirren", 214), ("Osmund", 96))]

    class NS:
        pass

    class Retriever:
        def index(self, chunks):
            pass

        def retrieve(self, query, k):
            hits = [c for c in pool if c.title in query] or pool
            return [RetrievedChunk(chunk=c, score=1.0 / r, rank=r) for r, c in enumerate(hits, 1)]

    class Gen:
        def __init__(self, plan, read):
            self.plan, self.read, self.prompts = plan, read, []

        def generate(self, prompt, max_tokens=None):
            self.prompts.append(prompt)
            m = GenMetrics(tokens_per_s=10.0, ttft_s=0, peak_memory_mb=1.0, completion_tokens=3)
            if "Break the question" in prompt:
                return self.plan, m
            if "collecting evidence" in prompt:
                return "KEEP: 1\nNEXT: ANSWER", m
            if "gathering evidence" in prompt:
                return "DONE", m
            if "side by side" in prompt:
                return self.read, m
            return "214 m" if "How deep is Tirren" in prompt else "96 m" if "How deep" in prompt else "Osmund", m

    def run(q, mode, plan="", read="T: 214 m\nO: 96 m\nAnswer: Tirren", **flags):
        cfg = NS(); cfg.pipeline = NS(); cfg.retrieval = NS()
        cfg.pipeline.mode, cfg.pipeline.max_hops, cfg.retrieval.top_k = mode, 3, 2
        cfg.pipeline.max_subquestions, cfg.pipeline.sub_max_hops = 3, 2
        for k, v in flags.items():
            setattr(cfg.pipeline, k, v)
        p = MultiHopPipeline.__new__(MultiHopPipeline)
        p.cfg, p.retriever, p.reranker, p.generator = cfg, Retriever(), None, Gen(plan, read)
        return p.run_example(Example(id="q", question=q, answer="Tirren", hops=2, qtype="comparison",
                                     chunks=pool, gold_chunk_ids=[])), p.generator.prompts

    q, both = "Which lake is deeper, Tirren or Osmund?", "1. How deep is Tirren?\n2. How deep is Osmund?"
    facts = "- Tirren is 214 m deep.\n- Osmund is 96 m deep."
    on = {"compare_read": True}
    for mode, plan in (("multihop_ircot", ""), ("orchestrator", both)):
        off, prompts = run(q, mode, plan)
        assert off.answer == "Osmund" and "+compare" not in off.stop_reason
        res, seen = run(q, mode, plan, **on)                   # the last read and nothing else
        assert res.answer == "Tirren" and res.stop_reason == off.stop_reason + "+compare"
        assert seen[:-1] == prompts[:-1] and prompts[-1] == PROMPT.format(context=facts, question=q)
        # no answer in it, or yes to a question that is not yes/no: read as before, one call more
        for bad in ("Tirren, I think.", "Both are lakes.\nAnswer: yes"):
            res, again = run(q, mode, plan, read=bad, **on)
            assert res.answer == "Osmund" and res.stop_reason == off.stop_reason
            assert again[:-2] + again[-1:] == prompts and res.gen_calls == off.gen_calls + 1
        # a question that does not compare never gets it
        w = "Which lake did Ann Lee swim in?"
        assert run(w, mode, plan, **on)[1] == run(w, mode, plan)[1]
        if mode == "multihop_ircot":
            assert seen[-1] == COMPARE_PROMPT.format(context=facts, question=q)
        else:                                                 # the agent's lookups go with the sentences
            assert "- How deep is Tirren? Answer: 214 m\n- How deep is Osmund? Answer: 96 m" in seen[-1]
            one = "1. Which lake is deeper, Tirren or Osmund?"      # one planned lookup: not asked
            assert run(q, mode, one, **on)[1] == run(q, mode, one)[1]


def test_whole_pool():
    """retrieval.method: pool (src/retrieval/pool.py): one read of everything."""
    from src.config import load_config
    from src.pipeline.multihop import COMPARE_PROMPT, PROMPT, MultiHopPipeline
    from src.retrieval.base import get_retriever
    from src.serving.runner_mlx import GenMetrics
    from src.types import Example

    pool = [Chunk(chunk_id=f"{t}::{j}", title=t, text=f"{t} line {j}.", sent_idx=j)
            for t in ("Osmund", "Arle", "Tirren") for j in range(8)]   # 24, more than any k
    facts = "\n".join(f"- ({c.title}) {c.text}" for c in pool)

    class Gen:
        def __init__(self):
            self.prompts = []

        def generate(self, prompt, max_tokens=None):
            self.prompts.append(prompt)
            m = GenMetrics(tokens_per_s=10.0, ttft_s=0, peak_memory_mb=1.0, completion_tokens=3)
            return "Answer: Tirren" if "side by side" in prompt else "Tirren", m

    for name in ("whole_pool_compare", "whole_pool_compare_2wiki", "whole_pool_compare_musique"):
        cfg = load_config(f"configs/{name}.yaml")
        for q, prompt in (("Which lake is deeper, Tirren or Osmund?", COMPARE_PROMPT),
                          ("Which lake did Ann Lee swim in?", PROMPT)):
            p = MultiHopPipeline.__new__(MultiHopPipeline)
            p.cfg, p.retriever, p.reranker, p.generator = cfg, get_retriever(cfg), None, Gen()
            res = p.run_example(Example(id="q", question=q, answer="Tirren", hops=2,
                                        chunks=pool, gold_chunk_ids=["Arle::7"]))
            assert p.generator.prompts == [prompt.format(context=facts, question=q)]
            assert res.answer == "Tirren" and res.gen_calls == len(res.hops) == 1
            assert [h.chunk for h in res.hops[0].retrieved] == pool


def test_compose():
    """One flag's effect out of a run with two (src/eval/compose.py)."""
    from src.eval.compose import compose
    def made(name, answers):
        return (name, {i: {"id": i, "answer_pred": a} for i, a in answers.items()},
                {i: {"id": i, "run": name, "steps": [{"plan": ["x"] * n}]}
                 for i, n in (("a", 1), ("b", 2), ("c", 4))})
    base, arm = made("base", {"a": "1", "b": "2", "c": "3"}), made("arm", {"a": "7", "b": "8", "c": "9"})
    rows, traces, take = compose(base, arm, "one")
    assert take == {"a"} and [rows[i]["answer_pred"] for i in "abc"] == ["7", "2", "3"]
    assert [traces[i]["run"] for i in "abc"] == ["arm", "base", "base"]
    assert [r["answer_pred"] for r in compose(base, arm, "more")[0].values()] == ["1", "8", "9"]
    arm[2]["b"]["steps"][0]["plan"] = ["y"]
    try:
        compose(base, arm, "one")
        raise SystemExit("plans that differ must stop it")
    except AssertionError:
        pass


def test_replan():
    """pipeline.replan: the planner's follow-up after a one-lookup plan."""
    from src.agent.memory import score_steps
    from src.agent.orchestrator import REPLAN_PROMPT, parse_next
    from src.eval import agent_drops, agent_misses, agent_traces
    from src.eval.run_qa import score_row, trace_record
    from src.pipeline.multihop import MultiHopPipeline
    from src.serving.runner_mlx import GenMetrics
    from src.types import Example

    # the reply: case, a number in front and quotes around it do not matter
    born = "Where was Ann Lee born?"
    for text in (f"NEXT: {born}", f"next:{born}", f"2. NEXT: {born}", f"Next lookup: 2) {born}",
                 f'NEXT: "{born}"', f'"NEXT: {born}"', f"Not yet.\nNEXT: {born}\nDONE",
                 f"NEXT: {born} Answer: Paris"):
        assert parse_next(text) == born, text
    assert parse_next('NEXT: "Night Orchard" was shot where?') == '"Night Orchard" was shot where?'
    for text in ("DONE", "done.", "1. Done", '"DONE"', f"DONE\nNEXT: {born}", "NEXT: DONE", "NEXT:",
                 "NEXT: none", "", "Paris", born, f"2. {born}"):
        assert parse_next(text) is None, text

    texts = {"Film::0": "Night Orchard is a film directed by Ann Lee.", "Film::1": "It was shot in Rome.",
             "Ann Lee::0": "Ann Lee is a director.", "Ann Lee::1": "She was born in Paris."}
    pool = [Chunk(chunk_id=c, text=t, title=c.split("::")[0]) for c, t in texts.items()]

    class NS:
        pass

    class Retriever:
        def __init__(self):
            self.queries = []

        def index(self, chunks):
            pass

        def retrieve(self, query, k):
            self.queries.append(query)
            ids = ["Ann Lee::0", "Ann Lee::1"] if "born" in query else ["Film::0", "Film::1"]
            return [RetrievedChunk(chunk=next(c for c in pool if c.chunk_id == i), score=1.0 / r,
                                   rank=r) for r, i in enumerate(ids, 1)]

    class Gen:
        """One search per lookup; the replanner's replies in order."""
        def __init__(self, plan, nexts, keep):
            self.plan, self.nexts, self.keep, self.prompts = plan, list(nexts), keep, []

        def generate(self, prompt, max_tokens=None):
            self.prompts.append(prompt)
            m = GenMetrics(tokens_per_s=10.0, ttft_s=0, peak_memory_mb=1.0, completion_tokens=3)
            if "Break the question" in prompt:
                return self.plan, m
            if "being answered by simple lookups" in prompt:
                return self.nexts.pop(0), m
            if "collecting evidence" in prompt:
                return f"KEEP: {self.keep}\nNEXT: ANSWER", m
            return ("Ann Lee" if "Question: Who directed Night Orchard?" in prompt else "Paris"), m

    q = "Where was the director of Night Orchard born?"
    ex = Example(id="q", question=q, answer="Paris", hops=2, qtype="bridge", chunks=pool,
                 gold_chunk_ids=["Film::0", "Ann Lee::1"])

    def run(plan, nexts=(), keep="1", cap=3, **flags):
        cfg = NS(); cfg.pipeline = NS(); cfg.retrieval = NS()
        cfg.pipeline.mode = "orchestrator"
        cfg.pipeline.max_subquestions = cap
        cfg.pipeline.sub_max_hops = 2
        cfg.retrieval.top_k = 2
        for k, v in flags.items():
            setattr(cfg.pipeline, k, v)
        p = MultiHopPipeline.__new__(MultiHopPipeline)
        p.cfg, p.retriever, p.reranker, p.generator = cfg, Retriever(), None, Gen(plan, nexts, keep)
        res = p.run_example(ex)
        assert p.generator.nexts == list(nexts)[len(asks(res)):] and res.gen_calls == len(p.generator.prompts)
        return res, p.generator.prompts, p.retriever.queries

    def asks(res):
        return [s for s in res.steps if s.get("role") == "replanner"]

    def bare(steps):
        return [s for s in steps if s.get("role") != "replanner"]

    def subs(res):
        return [s for s in res.steps if "sub_answer" in s]

    one, chain = "1. Who directed Night Orchard?", "1. Who directed Night Orchard?\n2. Where was #1 born?"
    on = {"replan": "single"}

    # off, named or not: the calls there were before
    off, prompts, queries = run(one)
    assert off.stop_reason == "subs=1" and off.notebook == ["Film::0"] and len(prompts) == 4
    res, again, _ = run(one, replan=False)
    assert again == prompts and res.steps == off.steps and asks(off) == []

    # a plan of two lookups is never asked about
    off2, prompts2, queries2 = run(chain)
    res, again, _ = run(chain, **on)
    assert again == prompts2 and res.steps == off2.steps and res.stop_reason == off2.stop_reason == "subs=2"

    # DONE: one call after the lookup is read, and nothing else is different
    res, done, _ = run(one, ["DONE"], **on)
    assert done[:3] + done[4:] == prompts and len(done) == 5
    assert done[3] == REPLAN_PROMPT.format(question=q, lookups="1. Who directed Night Orchard? Answer: Ann Lee")
    assert res.answer == off.answer and res.notebook == off.notebook and res.stop_reason == "subs=1"
    assert res.reasoning_tokens == off.reasoning_tokens + 3               # its tokens are counted
    assert bare(res.steps) == off.steps and res.steps[-1] == {"role": "replanner", "after": 0,
                                                             "reply": "DONE", "next": None}

    # NEXT: the lookup runs as the same one planned would, and its kept sentence is in the final read
    res, nxt, queries = run(one, [f"NEXT: {born}", "DONE"], **on)
    assert queries == queries2 and res.notebook == off2.notebook == ["Film::0", "Ann Lee::0"]
    assert nxt[1:3] + nxt[4:6] + nxt[7:] == prompts2[1:] and len(nxt) == len(prompts2) + 2
    assert "Ann Lee is a director." in nxt[-1] and "Ann Lee is a director." not in prompts[-1]
    assert nxt[6] == REPLAN_PROMPT.format(question=q, lookups="1. Who directed Night Orchard? Answer: Ann Lee"
                                                              f"\n2. {born} Answer: Paris")
    assert [(s["after"], s["next"]) for s in asks(res)] == [(0, born), (1, None)]
    assert [(s["sub"], s["sub_question"], s["planned"]) for s in subs(res)][1] == (1, born, born)
    assert res.stop_reason == "subs=2+replan" and [h.hop for h in res.hops] == [0, 1]
    assert res.steps[0]["plan"] == ["Who directed Night Orchard?"]        # as first written
    # #k is filled as in a plan, and the answer's sentence joins as for a planned lookup
    res, _, queries = run(one, ["NEXT: Where was #1 born?", "DONE"], keep_answer_sentence=True, **on)
    assert queries == queries2 and subs(res)[1]["planned"] == "Where was #1 born?"
    assert subs(res)[1]["added"] == ["Ann Lee::1"] and res.notebook == ["Film::0", "Ann Lee::0", "Ann Lee::1"]

    # a lookup already asked, or a reply that cannot be read, stops it
    for reply in ('NEXT: who directed "Night Orchard"', "NEXT: Who directed Night Orchard", born, "Paris", ""):
        res, stopped, _ = run(one, [reply], **on)
        assert stopped == done and res.stop_reason == "subs=1" and res.steps[-1]["next"] is None
        assert res.steps[-1]["reply"] == reply
    res, _, queries = run(one, [f"NEXT: {born}", "NEXT: where was Ann Lee born"], **on)
    assert queries == queries2 and res.stop_reason == "subs=2+replan"

    # the cap counts every lookup: the last one it allows is not followed by a question
    more = [f"NEXT: {born}", "NEXT: When was Ann Lee born?", "NEXT: What did Ann Lee direct?"]
    res, _, queries = run(one, more, **on)
    assert queries == queries2 + ["When was Ann Lee born?"] and len(asks(res)) == 2
    assert res.stop_reason == "subs=3+replan"
    assert len(asks(run(one, more, cap=2, **on)[0])) == 1
    res, capped, _ = run(one, more, cap=1, **on)
    assert capped == prompts and asks(res) == []

    # after a plan that could not be read, too; the older suffixes stay last
    res, _, queries = run("I would look it up.", ["NEXT: Who directed Night Orchard?", "DONE"], **on)
    assert queries == [q, "Who directed Night Orchard?"] and res.stop_reason == "subs=2+plan_fallback+replan"
    thin, _, _ = run(one, [f"NEXT: {born}", "DONE"], final_min_notebook=3, **on)
    none, _, _ = run(one, [f"NEXT: {born}", "DONE"], keep="none", **on)
    assert thin.stop_reason == "subs=2+replan+thin" and none.stop_reason == "subs=2+replan+fallback"
    assert score_row(ex, thin)["fallback"] == 0 and score_row(ex, none)["fallback"] == 1

    # what reads the traces sees the lookups and passes over the planner's follow-ups
    gold, titles = {"q": (["Paris"], texts)}, {"q": ["Film", "Ann Lee"]}
    for res in (thin, none, run(one, [f"NEXT: {born}", "DONE"], **on)[0]):
        row, rec = {"q": dict(score_row(ex, res), em=0.0)}, trace_record(ex, res)
        assert [s["sub_answer"] for s in agent_traces.lookups(rec)] == ["Ann Lee", "Paris"]
        assert agent_traces.plan_shape(agent_traces.plan_step(rec)["plan"]) == "one"
        for mod in (agent_traces, agent_drops, agent_misses):
            assert mod.tables(row, {"q": rec}, gold, titles) == \
                mod.tables(row, {"q": dict(rec, steps=bare(rec["steps"]))}, gold, titles)
        assert [r[:2] for r in score_steps(ex, res)] == [("planner", "planner"), ("subagent", 0), ("subagent", 1)]


def test_agent_never():
    """agent_never: what a lookup's later search asked, and the never retrieved one by one."""
    from src.eval import agent_never as N

    # possessives and the words of the lookup do not count as new
    assert N.new_names("Who was Assistant Secretary under Roger O. Egeberg?",
                       "Who was Roger O. Egeberg's Assistant Secretary?") == set()
    assert N.new_names("When was Ava DuVernay born?", "Ava DuVernay birth date") == set()
    assert N.new_names("Who was the 40th President?", "Who was the 39th President?") == {"39th"}
    texts = {"Kiss::0": "Kiss and Tell stars Shirley Temple.", "Temple::0": "Shirley Temple was an actress.",
             "Temple::1": "She served as Chief of Protocol.", "Other::0": "Lyon is a city."}
    lk, q = "What position was held by Shirley Temple?", "What position was held by the star of Kiss and Tell?"
    one = [(lk, ["Temple::0"])]
    assert N.second_kind(lk, q, one, texts) == "none"
    assert N.second_kind(lk, q, one + [("positions held by Shirley Temple", [])], texts) == "restates"
    assert N.second_kind(lk, q, one + [("Shirley Temple Kiss and Tell", [])], texts) == "question"
    assert N.second_kind("Who starred in it?", q, [("Who starred in it?", ["Kiss::0"]),
                                                   ("Shirley Temple roles", [])], texts) == "shown"
    assert N.second_kind(lk, q, one + [("Shirley Temple Ghana ambassador", [])], texts) == "own"
    assert N.new_title("Who starred in Kiss?", "Temple career", {"Kiss", "Temple", "Other"})
    assert not N.new_title("Who starred in Kiss?", "Kiss cast", {"Kiss", "Temple", "Other"})

    def trace(plan, subs, answers, replan=()):
        steps = [{"role": "planner", "question": q, "plan": plan}]
        hops = []
        for k, (asked, searched) in enumerate(subs):
            for query, shown in searched:
                steps.append({"role": "subagent", "sub": k, "sub_question": asked, "query": query,
                              "shown": shown, "kept": shown[:1]})
                hops.append({"query": query, "retrieved": shown})
            steps.append({"role": "subagent", "sub": k, "sub_question": asked, "planned": asked,
                          "sub_answer": answers[k], "kept": searched[0][1][:1]})
        steps += [{"role": "replanner", "reply": r} for r in replan]
        return {"steps": steps, "hops": hops, "notebook": [s for _, sh in subs[0][1] for s in sh[:1]],
                "stop_reason": f"subs={len(subs)}"}

    # q1: the right paragraph found, its answer sentence not: never retrieved, para_partly
    t1 = trace(["Who starred in Kiss and Tell?", "What position was held by #1?"],
               [("Who starred in Kiss and Tell?", [("Who starred in Kiss and Tell?", ["Kiss::0"])]),
                (lk, [(lk, ["Temple::0"]), ("Shirley Temple positions", ["Temple::0", "Other::0"])])],
               ["Shirley Temple", "actress"])
    # q2: right; q3: read (the string in the notebook)
    t2 = trace(["x"], [("x", [("x", ["Temple::1"])])], ["Chief of Protocol"])
    t3 = trace(["x"], [("x", [("x", ["Temple::1"]), ("x Lyon", ["Other::0"])])], ["Lyon"], ["DONE"])
    rows = {"q1": {"em": "0.0", "qtype": "bridge", "answer_pred": "actress"},
            "q2": {"em": "1.0", "qtype": "bridge", "answer_pred": "Chief of Protocol"},
            "q3": {"em": "0.0", "qtype": "bridge", "answer_pred": "Lyon"}}
    traces = {"q1": t1, "q2": t2, "q3": t3}
    gold = {i: (["Chief of Protocol"], texts) for i in rows}
    titles = {i: ["Kiss", "Temple"] for i in rows}
    per = N.never_rows(rows, traces, gold, titles)
    assert [r["id"] for r in per] == ["q1"]
    r = per[0]
    assert (r["shape"], r["replan"], r["miss"], r["named"]) == ("chain", "planned", "para_partly", "lookup")
    assert (r["touched_by"], r["touched_second"], r["touched_second_names"]) == (2, "restates", 1)
    assert r["neighbour_retrieved"] == 1 and r["seconds"] == "none | restates" and r["any_second_names"] == 1
    assert "Chief" not in r["lookups_asked"] and r["lookups_asked"].endswith("Shirley Temple positions = actress")
    s = {x["miss"]: x for x in N.summary(per)}
    assert s["all"]["n"] == 1 and s["para_partly"]["touched_restates"] == 1 and "title" not in s
    sec = {x["outcome"]: x for x in N.second_table(rows, traces, gold)}
    assert sec["not_retrieved"]["lookups"] == 2 and sec["not_retrieved"]["later_search"] == 1
    assert sec["right"]["none"] == 1 and sec["in_context"]["question"] == 0 and sec["in_context"]["own"] == 1
    assert sec["all"]["lookups"] == 4 and sec["not_retrieved"]["new_title"] == 0

    # moves: the control had q2 never retrieved; the run has it right
    base = dict(traces, q2=trace(["x"], [("x", [("x", ["Other::0"])])], ["Lyon"]))
    base_rows = dict(rows, q2={"em": "0.0", "qtype": "bridge", "answer_pred": "Lyon"})
    mv = {(m["control"], m["run"]): m for m in N.moves_table(rows, traces, base_rows, base, gold)}
    assert set(mv) == {("not_retrieved", "right"), ("not_retrieved", "not_retrieved")}
    assert mv[("not_retrieved", "not_retrieved")]["same_answer"] == 1
    assert mv[("not_retrieved", "right")]["one_lookup_plan"] == 1


def test_agent_ends():
    """agent_ends: how a question's lookups ended (the cap, the follow-up) against the outcome."""
    from src.eval import agent_ends as E

    q = "In what city was the director of Night Orchard born?"
    texts = {"Film::0": "Night Orchard was directed by Ann Lee.", "Lee::0": "Ann Lee was born in Paris.",
             "Lee::1": "She lives in Lyon."}

    def trace(plan, subs, replies=(), reply=None, notebook=("Film::0", "Lee::0")):
        steps = [{"role": "planner", "question": q, "plan": plan,
                  "reply": reply if reply is not None else "\n".join(f"{k}. {p}" for k, p in enumerate(plan, 1))}]
        for k, (asked, ans) in enumerate(subs):
            steps.append({"role": "subagent", "sub": k, "sub_question": asked, "planned": asked,
                          "sub_answer": ans, "kept": []})
            if k < len(replies):
                steps.append({"role": "replanner", "after": k, "reply": replies[k], "next": None})
        return {"steps": steps, "hops": [{"retrieved": ["Film::0", "Lee::0", "Lee::1"]}],
                "notebook": list(notebook), "stop_reason": f"subs={len(subs)}"}

    who, born = ("Who directed Night Orchard?", "Ann Lee"), ("Where was Ann Lee born?", "Paris")
    four = "1. a\n2. b\n3. c\n4. d"
    t = {"cut": trace(["a", "b", "c"], [who, born, ("c", "x")], reply=four),
         "planned": trace([who[0], "Where was #1 born?"], [who, born]),
         "off": trace([q], [(q, "Paris")]),
         "done": trace([q], [(q, "Paris")], ["DONE"]),
         "refused": trace([q], [(q, "Lyon")], [f"NEXT: {q}"]),
         "added_done": trace([who[0]], [who, born], [f"NEXT: {born[0]}", "DONE"]),
         "added_refused": trace([who[0]], [who, ("Ann Lee", "not specified")], ["NEXT: Ann Lee", "NEXT: Ann Lee"]),
         "added_cap": trace([who[0]], [who, born, ("Paris", "yes")], [f"NEXT: {born[0]}", "NEXT: Paris"])}
    assert [E.end_of(t[k]) for k in E.ENDS] == list(E.ENDS)
    # a plan that lists exactly the cap is not cut, and three lookups that stopped on DONE are not the cap's
    assert E.end_of(trace(["a", "b", "c"], [who, born, ("c", "x")])) == "planned"
    assert E.end_of(trace([who[0]], [who, born, ("c", "x")], ["NEXT: b", "NEXT: c", "DONE"])) == "added_done"

    gold = (["Paris"], texts)
    assert not E.plan_gold(t["added_cap"], gold[0]) and E.added_gold(t["added_cap"], gold[0])
    assert E.plan_gold(trace(["Was Ann Lee born in Paris?"], [who]), gold[0])
    assert not E.plan_gold(trace(["x"], [who]), ["yes"])
    assert not E.gold_in("Paris is big", "Was she born in Paris?", ["Paris"])     # the question holds it

    ids = list(E.ENDS)
    rows = {k: {"qtype": "bridge", "em": "1.0" if k in ("planned", "done", "added_cap") else "0.0",
                "answer_pred": "Paris" if k in ("planned", "done", "added_cap") else "Lyon"} for k in ids}
    rows["cut"]["qtype"] = "comparison"
    base_rows = {k: dict(r, em="1.0" if k in ("done", "refused") else "0.0") for k, r in rows.items()}
    traces = {k: t[k] for k in ids}
    # the notebook holds no gold for added_refused: the string was retrieved, so dropped
    traces["added_refused"] = dict(t["added_refused"], notebook=["Lee::1"])
    f = E.facts(rows, traces, {k: gold for k in ids}, base_rows, traces)
    assert f["added_refused"]["run"] == "dropped" and f["refused"]["run"] == "in_context"
    assert f["added_cap"]["added"] == 2 and f["added_cap"]["added_echo"] == 1
    assert f["added_refused"]["last_non_answer"] and not f["added_done"]["last_non_answer"]
    assert f["done"]["restate"] == "whole" and f["planned"]["restate"] == "part"
    tab = {(r["qtype"], r["end"]): r for r in E.ends_table(f)}
    a = tab[("all", "all")]
    assert a["n"] == 8 and a["right"] == 3 and (a["won"], a["lost"]) == (2, 1)
    assert tab[("bridge", "refused")]["lost"] == 1 and tab[("bridge", "added_cap")]["won"] == 1
    assert tab[("comparison", "cut")]["n"] == 1 and ("comparison", "done") not in tab
    assert a["with_echo"] == 2 and a["with_echo_right"] == 1 and a["added_gold"] == 1
    assert a["wrong_dropped"] == 1 and a["final_last_right"] == 2    # added_cap answers an earlier lookup
    cap = E.cap_rows(rows, traces, f)
    assert [r["id"] for r in cap] == ["cut", "added_cap"]
    assert cap[1]["follow_ups"] == "NEXT: Where was Ann Lee born? | NEXT: Paris"
    assert cap[1]["lookups_asked"].startswith("Who directed Night Orchard? = Ann Lee | ")


def test_agent_handoffs():
    """agent_handoffs: what each answer pasted into a later lookup had behind it."""
    from src.eval import agent_handoffs as H

    q = "In what city was the director of Night Orchard born?"
    texts = {"Film::0": "Night Orchard was directed by Ann Lee.", "Lee::0": "Ann Lee was born in Paris.",
             "Lee::1": "She lives in Lyon.", "Bo::0": "Bo Ray wrote Night Orchard."}

    def trace(plan, subs, notebook=("Film::0", "Lee::0")):
        steps = [{"role": "planner", "question": q, "plan": plan}]
        for k, (planned, asked, ans, shown, kept, added) in enumerate(subs):
            steps.append({"role": "subagent", "sub": k, "sub_question": asked, "query": asked,
                          "shown": shown, "kept": kept})
            steps.append({"role": "subagent", "sub": k, "sub_question": asked, "planned": planned,
                          "sub_answer": ans, "kept": kept, "added": added})
        return {"steps": steps, "hops": [{"retrieved": ["Film::0", "Lee::0", "Lee::1", "Bo::0"]}],
                "notebook": list(notebook), "stop_reason": f"subs={len(subs)}"}

    who, born = "Who directed Night Orchard?", "Where was #1 born?"
    film, all4 = ["Film::0"], ["Film::0", "Bo::0", "Lee::0", "Lee::1"]
    t = {"kept": trace([who, born], [(who, who, "Ann Lee", film, film, []),
                                     (born, "Where was Ann Lee born?", "Paris", all4, ["Lee::0"], [])]),
         "added": trace([who, born], [(who, who, "Ann Lee", film, [], film),
                                      (born, "Where was Ann Lee born?", "Paris", all4, [], ["Lee::0"])]),
         "shown": trace([who, born], [(who, who, "Ann Lee", film, [], []),
                                      (born, "Where was Ann Lee born?", "Lyon", all4, [], [])]),
         "nowhere": trace([who, born], [(who, who, "Annie Lee", film, film, []),
                                        (born, "Where was Annie Lee born?", "Lyon", all4, [], [])]),
         "non_answer": trace([who, born], [(who, who, "not specified", film, [], []),
                                           (born, "Where was not specified born?", "Lyon", all4, [], [])]),
         "off": trace([who, born], [(who, who, "Bo Ray", ["Bo::0"], ["Bo::0"], []),
                                    (born, "Where was Bo Ray born?", "Lyon", all4, [], [])]),
         # one lookup planned, two added by the follow-up: the second holds the first's answer,
         # the third holds no earlier answer and is no handoff
         "replan": trace([who], [(who, who, "Ann Lee", film, film, []),
                                 ("", "Ann Lee birthplace", "Paris", all4, ["Lee::0"], []),
                                 ("", "Where is it?", "France", all4, [], [])])}
    assert [H.back_of(t[k], 0, texts) for k in ("kept", "added", "shown", "nowhere", "non_answer", "off")] \
        == ["kept", "added", "shown", "nowhere", "non_answer", "kept"]
    assert H.handoffs(t["kept"]) == [(0, 1, "ref")] and H.handoffs(t["replan"]) == [(0, 1, "added")]
    assert H.handoffs(trace([who], [(who, who, "Ann Lee", film, film, [])])) == []
    # #k as planned, not as asked; a reference to itself or a later lookup is no handoff
    assert H.handoffs(trace(["a #2", "b #1 #2"], [("a #2", "a", "x", [], [], []),
                                                 ("b #1 #2", "b x", "y", [], [], [])])) == [(0, 1, "ref")]

    ids = list(t)
    right = {"kept", "added", "nowhere", "replan"}
    rows = {k: {"qtype": "bridge", "em": "1.0" if k in right else "0.0",
                "answer_pred": "Paris" if k in right else "Lyon"} for k in ids}
    gold = {k: (["Paris"], texts) for k in ids}
    titles = {k: ["Night Orchard", "Ann Lee"] for k in ids}
    hs = H.handoff_rows(rows, t, gold, titles)
    by = {h["id"]: h for h in hs}
    assert len(hs) == len(ids) and by["off"]["on_path"] == 0 and by["kept"]["on_path"] == 1
    assert by["non_answer"]["on_path"] == 0 and by["shown"]["outcome"] == "in_context"
    assert (by["replan"]["k"], by["replan"]["j"], by["replan"]["via"]) == (1, 2, "added")
    assert by["kept"]["answer"] == "Ann Lee" and "Paris" not in by["kept"].values()

    tab = {(r["run"], r["via"], r["back"]): r for r in H.back_table([("run", hs)])}
    a = tab[("run", "all", "all")]
    assert a["handoffs"] == 7 and a["questions"] == 7 and a["right"] == 4 and a["on_path"] == 5
    assert tab[("run", "ref", "kept")]["handoffs"] == 2 and tab[("run", "ref", "kept")]["em"] == 0.5
    assert tab[("run", "added", "kept")]["handoffs"] == 1 and ("run", "added", "shown") not in tab
    assert tab[("run", "ref", "shown")]["wrong_in_context"] == 1

    other = {k: k in ("kept", "shown") for k in ids}
    qt = {r["split"]: r for r in H.questions_table([("run", hs, {k: k in right for k in ids}, other)])}
    assert qt["backed"]["n"] == 4 and qt["unbacked"]["n"] == 3 and qt["all"]["n"] == 7
    assert qt["off_path"]["n"] == 2 and qt["backed_off_path"]["n"] == 1
    assert (qt["all"]["won"], qt["all"]["lost"]) == (3, 1) and qt["unbacked"]["em"] == round(1 / 3, 4)
    assert qt["on_path"]["on_path_all"] == 5


def test_agent_handoff_types():
    """agent_handoff_types: whether a handed-on answer is the kind its lookup asked for."""
    from src.eval import agent_handoff_types as T

    assert T.expected_type("Who directed Night Orchard?") == "person"
    assert T.expected_type("Where was #1 born?") == "place"
    assert T.expected_type("In which country was Ann Lee born?") == "place"
    assert T.expected_type("When was #1 founded?") == "date"
    assert T.expected_type("What years was the car sold?") == "date"
    assert T.expected_type("How many people live in Paris?") == "number"
    assert T.expected_type("Who was born first, and when?") == "person"  # the earliest cue
    assert T.expected_type("Was #1 born in Paris?") == "yesno"
    assert T.expected_type("What Kentucky county has a population of 60,316?") == "other"
    assert T.expected_type("Which film did #1 direct?") == "other"
    forms = {"yes": "yesno", "No.": "yesno", "1983": "date_number", "June 3, 1990": "date_number",
             "about 2,000 people": "date_number", "twelve": "date_number", "the 1990s": "date_number",
             "1984 South Asian Games": "mixed", "Ann Lee": "words"}
    assert {a: T.answer_form(a) for a in forms} == forms
    q = "In what city was the director of Night Orchard born?"
    assert T.check_of("Who directed Night Orchard?", "Ann Lee", q) == "pass"
    assert T.check_of("Who is the actor Ann Lee?", "Ann Lee", q) == "in_lookup"
    assert T.check_of("Who directed the film?", "Night Orchard", q) == "in_question"
    assert T.check_of("When was #1 founded?", "Paris", q) == "type_mismatch"
    assert T.check_of("Who directed Night Orchard?", "1983", q) == "type_mismatch"
    assert T.check_of("Was Ann Lee born in Paris?", "Ann Lee", q) == "in_lookup"
    assert T.check_of("Was it in France?", "Paris", q) == "type_mismatch"
    assert T.check_of("When did #1 open?", "the 1984 Games", q) == "pass"  # mixed passes

    traces = {i: {"steps": [{"role": "planner", "question": q, "plan": []}]} for i in "abcd"}
    hs = [{"id": "a", "lookup": "Who directed Night Orchard?", "answer": "Ann Lee", "on_path": 1, "outcome": "right"},
          {"id": "a", "lookup": "Where was Ann Lee born?", "answer": "Paris", "on_path": 1, "outcome": "right"},
          {"id": "b", "lookup": "Who is the actor Ann Lee?", "answer": "Ann Lee", "on_path": 0,
           "outcome": "in_context"},
          {"id": "c", "lookup": "When was #1 founded?", "answer": "Lyon", "on_path": 0, "outcome": "dropped"},
          {"id": "d", "lookup": "Who directed Night Orchard?", "answer": "Bo Ray", "on_path": 0, "outcome": "right"}]
    ty = T.typed(hs, traces)
    assert [h["check"] for h in ty] == ["pass", "pass", "in_lookup", "type_mismatch", "pass"]
    assert ty[3]["expected"] == "date" and ty[3]["form"] == "words" and ty[0]["answer"] == "Ann Lee"
    tab = {(r["expected"], r["check"]): r for r in T.checks_table([("run", ty)])}
    a = tab[("all", "all")]
    assert (a["handoffs"], a["on_path"], a["off_path"], a["questions"], a["right"]) == (5, 2, 3, 4, 2)
    assert tab[("person", "pass")]["handoffs"] == 2 and tab[("place", "pass")]["questions"] == 1
    assert tab[("date", "type_mismatch")]["wrong_dropped"] == 1 and ("place", "in_lookup") not in tab
    assert tab[("all", "pass")]["em"] == 1.0 and tab[("all", "in_lookup")]["wrong_in_context"] == 1

    right = {"a": True, "b": False, "c": False, "d": True}
    other = {"a": True, "b": True, "c": False, "d": False}
    qt = {(r["scope"], r["split"]): r for r in T.questions_table([("run", ty, right, other)])}
    assert qt[("all", "flagged")]["n"] == 2 and qt[("all", "passed")]["n"] == 2
    assert qt[("all", "flagged")]["lost"] == 1 and qt[("all", "passed")]["won"] == 1
    assert qt[("off_path", "all")]["n"] == 3 and qt[("off_path", "passed")]["n"] == 1
    assert qt[("off_path", "passed")]["em"] == 1.0 and qt[("all", "all")]["em_other"] == 0.5


def test_agent_stops():
    """agent_stops: the calls that come after the answer was already in hand."""
    from src.eval import agent_stops as S

    texts = {"A::0": "Night Orchard was directed by Ann Lee.", "B::0": "Ann Lee was born in Paris.",
             "C::0": "Bo Ray was born in Lyon."}
    plan = {"role": "planner", "question": "Where was the director of Night Orchard born?",
            "plan": ["Who directed Night Orchard?", "Where was #1 born?"]}

    def trace(answers, kept, final):
        steps = [plan]
        for a, k in zip(answers, kept):
            steps += [{"role": "subagent", "hop": 0, "kept": k},
                      {"role": "subagent", "sub_answer": a, "kept": k}]
        return {"answer_pred": final, "steps": steps, "hops": [{"retrieved": list(texts)}],
                "notebook": sorted({c for k in kept for c in k}), "stop_reason": "subs=2"}

    # stated and answered by lookup 2 (step 5); the gold string kept at step 4
    t = trace(["Ann Lee", "Paris"], [["A::0"], ["B::0"]], "Paris")
    at, n, by = S.walk(t, ["Paris"], texts)
    assert (at, n, by) == ({"stated": 5, "answered": 5, "kept": 4}, 5, 2)
    # the final answer stated by lookup 1 and repeated; the gold never answered or kept
    t2 = trace(["Lyon", "Lyon"], [["C::0"], []], "lyon")
    assert S.walk(t2, ["Paris"], texts) == ({"stated": 3, "answered": None, "kept": None}, 5, 1)
    # a lookup answered the gold, and the final answer is another
    t3 = trace(["Paris", "Lyon"], [["B::0"], ["C::0"]], "Bo Ray")
    assert S.walk(t3, ["Paris"], texts) == ({"stated": None, "answered": 3, "kept": 2}, 5, None)

    rows = {"a": {"qtype": "bridge", "gen_calls": "7", "em": "1"},
            "b": {"qtype": "bridge", "gen_calls": "6", "em": "0"},
            "c": {"qtype": "bridge", "gen_calls": "6", "em": "0"}}
    gold = {i: (["Paris"], texts) for i in rows}
    rs = {r["id"]: r for r in S.stop_rows(rows, {"a": t, "b": t2, "c": t3}, gold)}
    assert rs["a"]["after_stated"] == 2 and rs["a"]["after_kept"] == 3 and rs["a"]["final_calls"] == 2
    assert rs["a"]["stated_by"] == 2 and rs["a"]["shape"] == "chain" and rs["a"]["lookups"] == 2
    assert rs["b"]["after_answered"] == "" and rs["b"]["outcome"] == "dropped"
    assert rs["c"]["stated_by"] == "" and rs["c"]["after_answered"] == 3 and rs["c"]["outcome"] == "in_context"
    tab = {(r["group"], r["outcome"]): r for r in S.stops_table([("run", list(rs.values()))])}
    a = tab[("all", "all")]
    assert (a["n"], a["stated"], a["answered"], a["kept"], a["answered_lost"]) == (3, 2, 2, 2, 1)
    assert a["after_stated"] == 2.5 and a["calls"] == round(19 / 3, 3)
    assert tab[("shape=chain", "right")]["n"] == 1 and ("all", "not_retrieved") not in tab
    try:
        S.stop_rows({"a": dict(rows["a"], gen_calls="5")}, {"a": t}, gold)
        assert False, "fewer calls than steps and a final read must fail"
    except AssertionError as e:
        assert "calls for" in str(e)


def test_agent_known():
    """agent_known: what the closed-book reader answers, across the agent's outcomes."""
    from src.eval import agent_known as K

    texts = {"A::0": "Night Orchard was directed by Ann Lee.", "B::0": "Ann Lee was born in Paris."}
    plan = {"role": "planner", "question": "Where was the director of Night Orchard born?",
            "plan": ["Who directed Night Orchard?", "Where was #1 born?"]}

    def trace(final, kept):
        return {"answer_pred": final, "hops": [{"retrieved": list(texts)}], "notebook": kept,
                "steps": [plan, {"role": "subagent", "sub_answer": "Ann Lee", "kept": kept}]}

    rows = {"a": {"qtype": "bridge", "em": "1", "retrieval_correct": "1"},
            "b": {"qtype": "bridge", "em": "1", "retrieval_correct": "0"},
            "c": {"qtype": "bridge", "em": "0", "retrieval_correct": "1"},
            "d": {"qtype": "comparison", "em": "1", "retrieval_correct": "1"}}
    traces = {"a": trace("Paris", ["A::0", "B::0"]), "b": trace("Paris", []),
              "c": trace("Lyon", ["A::0", "B::0"]), "d": trace("yes", ["A::0"])}
    gold = {i: (["Paris"], texts) for i in "abc"}
    gold["d"] = (["yes"], texts)
    closed = {"a": {"answer_type": "span", "em": "1"}, "b": {"answer_type": "span", "em": "1"},
              "c": {"answer_type": "span", "em": "0"}, "d": {"answer_type": "yesno", "em": "1"}}
    hand = {"a": [{"on_path": 1}], "c": [{"on_path": 1}, {"on_path": 0}]}
    control = {"a": {"em": "1"}, "b": {"em": "0"}, "c": {"em": "1"}, "d": {"em": "0"}}
    rs = {r["id"]: r for r in K.known_rows(rows, traces, gold, closed, hand, control)}
    assert rs["a"]["handoff"] == "on_path" and rs["c"]["handoff"] == "off_path" and rs["b"]["handoff"] == "none"
    assert rs["b"]["cell"] == 1 and rs["a"]["cell"] == 0 and rs["c"]["outcome"] == "in_context"
    assert [rs[i]["move"] for i in "abcd"] == ["both", "won", "lost", "won"]
    assert rs["a"]["shape"] == "chain"
    tab = {(r["group"], r["answers"], r["outcome"]): r for r in K.known_table([("run", list(rs.values()))])}
    assert (tab[("all", "all", "right")]["n"], tab[("all", "all", "right")]["closed"]) == (3, 3)
    assert tab[("all", "span", "right")]["n"] == 2 and tab[("all", "span", "cell")]["closed_rate"] == 1.0
    assert tab[("all", "span", "right_complete")]["n"] == 1
    assert tab[("all", "all", "all")]["closed_rate"] == 0.75
    assert ("qtype=comparison", "span", "all") not in tab
    assert tab[("handoff=off_path", "all", "in_context")]["closed"] == 0
    mv = {(r["answers"], r["move"]): r for r in K.moves_table(list(rs.values()))}
    assert mv[("all", "won")]["n"] == 2 and mv[("span", "won")]["n"] == 1 and mv[("span", "neither")]["n"] == 0
    assert mv[("span", "neither")]["closed_rate"] == ""


def test_agent_second():
    """agent_second: what a lookup's second search repeats, and what holding the first back would show."""
    from src.eval import agent_second as S

    plan = {"role": "planner", "question": "Where was the director of Night Orchard born?",
            "plan": ["Who directed Night Orchard?", "Where was #1 born?"]}
    # pool ranking for every query: best first
    order = {"q1": ["A0", "A1", "X0", "X1"], "q1b": ["A0", "X0", "A1", "G1"],
             "q2": ["B0", "X1", "A0", "G2"], "q2b": ["B0", "X1", "G2", "G3"]}

    def rank(query, n):
        return order[query][:n]
    k = 2
    steps = [plan,
             {"role": "subagent", "sub": 0, "hop": 0, "query": "q1", "shown": ["A0", "A1"], "kept": ["A0"]},
             {"role": "subagent", "sub": 0, "hop": 1, "query": "q1b", "shown": ["X0"], "kept": []},
             {"role": "subagent", "sub": 0, "sub_answer": "Ann Lee", "kept": ["A0"]},
             {"role": "subagent", "sub": 1, "hop": 2, "query": "q2", "shown": ["B0", "X1"], "kept": ["X1"]},
             {"role": "subagent", "sub": 1, "hop": 3, "query": "q2b", "shown": ["B0"], "kept": ["B0"]},
             {"role": "subagent", "sub": 1, "sub_answer": "Paris", "kept": ["X1", "B0"]}]
    hops = [{"query": q, "retrieved": rank(q, k)} for q in ("q1", "q1b", "q2", "q2b")]
    trace = {"steps": steps, "hops": hops, "notebook": ["A0", "X1", "B0"], "answer_pred": "Paris"}
    assert [s for s, _ in S.lookup_searches(trace)] == [0, 1]
    assert S.held_back(rank, "q1b", ["A0", "A1"], k) == ["X0", "G1"]

    gold = {"A1", "G1", "G2", "B0"}
    r1, r2 = S.lookup_rows(trace, gold, rank, k)
    # lookup 0: A0 repeats (kept before, so not shown again); X0 new; held back: X0, G1
    assert (r1["repeat"], r1["new"], r1["reshown"], r1["kept_again"]) == (1, 1, 0, 0)
    assert (r1["gold_new"], r1["held_lookup"], r1["held_lost"]) == (0, 1, 0)
    # lookup 1: both repeat, B0 shown again and kept the second time (gold)
    assert (r2["repeat"], r2["new"], r2["reshown"], r2["kept_again"], r2["kept_again_gold"]) == (2, 0, 1, 1, 1)
    # held back from q2's own first search: G2, G3; from everything seen before: A0 is out too
    assert (r2["gold_new"], r2["held_lookup"], r2["held_seen"]) == (0, 1, 1)
    got, swapped = S.question_sets(trace, [r1, r2])
    assert got == {"A0", "A1", "X0", "B0", "X1"}
    # the second searches' X0 stays (held back shows it too); G1, G2, G3 come in
    assert swapped == got | {"G1", "G2", "G3"}

    rows = {"q": {"em": "0", "qtype": "bridge"}}
    gold_t = {"q": (["Lyon"], {"A0": "Night Orchard was directed by Ann Lee.", "G2": "Ann Lee was born in Lyon.",
                               "B0": "Ann Lee lived in Paris.", "A1": "", "X0": "", "X1": "", "G1": "", "G3": ""})}
    lr, qr = S.run_rows(rows, {"q": trace}, gold_t, {"q": sorted(gold)}, lambda i, q, n: rank(q, n), k)
    assert len(lr) == 2 and qr[0]["outcome"] == "not_retrieved" and qr[0]["twice"] == 2
    assert (qr[0]["answer_got"], qr[0]["answer_held"], qr[0]["complete_got"], qr[0]["complete_held"]) == (0, 1, 0, 1)
    assert qr[0]["answer_kept_again"] == 0
    gold_b = {"q": (["Paris"], gold_t["q"][1])}
    assert S.run_rows(rows, {"q": trace}, gold_b, {"q": sorted(gold)}, lambda i, q, n: rank(q, n), k)[1][0][
        "answer_kept_again"] == 1
    tab = {r["outcome"]: r for r in S.questions_table([("run", lr, qr)])}
    assert tab["not_retrieved"]["answer_gained"] == 1 and tab["all"]["answer_lost"] == 0
    _, qbad = S.run_rows(rows, {"q": trace}, gold_t, {"q": sorted(gold)}, lambda i, q, n: rank(q, n), k, bad={"q": 1})
    assert S.questions_table([("run", lr, qbad)])[-1]["reproduced"] == 0
    sec = {r["outcome"]: r for r in S.second_table([("run", lr, qr)])}
    assert sec["all"]["twice"] == 2 and sec["all"]["twice_share"] == 1.0 and sec["all"]["held_lookup"] == 2
    assert sec["all"]["repeat_mean"] == 1.5 and "right" not in sec
    assert S.not_reproduced(lambda i, q, n: rank(q, n), {"q": trace}, k) == {}
    assert S.not_reproduced(lambda i, q, n: rank(q, n)[::-1], {"q": trace}, k) == {"q": 4}


def test_score_row():
    from src.eval.run_qa import answer_type, score_row
    from src.types import Chunk, Example, HopTrace, PipelineResult, RetrievedChunk

    def hit(cid):
        return RetrievedChunk(chunk=Chunk(chunk_id=cid, text=""), score=1.0, rank=1)
    ex = Example(id="q", question="?", answer="yes", hops=2, qtype="comparison",
                 gold_chunk_ids=["a", "b"])
    res = PipelineResult(example_id="q", answer="Yes.", hops=[
        HopTrace(hop=0, query="?", retrieved=[hit("a"), hit("z")], gold_chunk_ids=["a", "b"])])
    row = score_row(ex, res)
    assert row["em"] == 1.0 and row["retrieval_correct"] == 0
    assert row["n_gold"] == 2 and row["n_gold_hit"] == 1 and row["gold_recall"] == 0.5
    assert row["answer_type"] == "yesno" and answer_type("Barack Obama") == "span"


def test_paragraph_recall():
    from src.eval.run_qa import paragraph_of, paragraph_recall
    assert paragraph_of("Ed Wood (film)::3") == "Ed Wood (film)"
    assert paragraph_of("p12::Some Title") == "p12"
    assert paragraph_of("A::B::4") == "A::B"
    # gold sentences 0 and 1 of X, sentence 2 of Y; we retrieved X::5 and nothing of Y
    n, hit, rec = paragraph_recall({"X::5", "Z::0"}, {"X::0", "X::1", "Y::2"})
    assert (n, hit, rec) == (2, 1, 0.5)
    assert paragraph_recall(set(), set()) == (0, 0, 0.0)


def test_paired_stats():
    from src.eval.stats import mcnemar, paired_bootstrap
    a = [1, 0, 0, 1, 0, 0, 1, 0]
    b = [1, 1, 0, 1, 1, 0, 1, 1]
    only_a, only_b, p = mcnemar(a, b)
    assert (only_a, only_b) == (0, 3) and abs(p - 0.25) < 1e-9   # 2 * 0.5**3
    assert mcnemar([1, 0], [1, 0]) == (0, 0, 1.0)
    diff, lo, hi = paired_bootstrap(a, b, n_boot=2000)
    assert abs(diff - 3 / 8) < 1e-9 and lo <= diff <= hi and lo >= 0.0
    d2, lo2, hi2 = paired_bootstrap(a, a, n_boot=200)
    assert d2 == 0.0 and lo2 == 0.0 and hi2 == 0.0
    from src.eval.stats import holm
    adj = holm([0.04, 0.01, 0.03])
    assert [round(x, 6) for x in adj] == [0.06, 0.03, 0.06]   # 3*0.01, 2*0.03, then monotone
    assert holm([0.5, 0.9]) == [1.0, 1.0] and holm([]) == []


def test_illusion_buckets():
    from src.eval.analyze import answer_in, bucket

    class Row:
        def __init__(self, **kw):
            self.__dict__.update(dict(em=1, retrieval_correct=0, cb_em=0, answer_type="span",
                                      ans_in_gold_ctx=False, para_recall=0.0, gold_recall=0.0))
            self.__dict__.update(kw)

    assert bucket(Row(em=0)) == "" and bucket(Row(retrieval_correct=1)) == ""
    assert bucket(Row(cb_em=1)) == "parametric"
    assert bucket(Row(answer_type="yesno")) == "yesno"
    assert bucket(Row(ans_in_gold_ctx=True, gold_recall=0.5)) == "shortcut"
    assert bucket(Row(para_recall=1.0, gold_recall=0.5)) == "paragraph"
    assert bucket(Row(para_recall=0.5, gold_recall=0.5)) == "partial"
    assert bucket(Row()) == "none"

    # evidence-first order: only the closed-book-right cases can move
    from src.eval.analyze import bucket_alt
    both = Row(cb_em=1, ans_in_gold_ctx=True, gold_recall=0.5)
    assert bucket(both) == "parametric" and bucket_alt(both) == "shortcut"
    assert bucket_alt(Row(cb_em=1)) == "parametric"
    assert bucket_alt(Row(cb_em=1, answer_type="yesno", ans_in_gold_ctx=None)) == "yesno"
    assert bucket_alt(Row(em=0)) == "" and bucket_alt(Row()) == "none"
    assert bucket_alt(Row(para_recall=1.0, gold_recall=0.5)) == "paragraph"

    # evidence ladder: yes/no falls back from rung 2 to 1 and from 5 to 4
    from src.eval.analyze import evidence_rungs
    r = evidence_rungs(Row(ans_in_gold_ctx=True, ans_in_nongold_ctx=False, gold_recall=0.5))
    assert r == {"all_sent": False, "answer_sent": True, "all_para": False,
                 "any_gold": True, "answer_any": True}
    r = evidence_rungs(Row(ans_in_gold_ctx=False, ans_in_nongold_ctx=True))
    assert r["answer_sent"] is False and r["answer_any"] is True and r["any_gold"] is False
    r = evidence_rungs(Row(ans_in_gold_ctx=None, ans_in_nongold_ctx=None, gold_recall=0.5,
                           para_recall=1.0))
    assert r == {"all_sent": False, "answer_sent": False, "all_para": True,
                 "any_gold": True, "answer_any": True}

    data = {"gold": {"A::0", "B::1"}, "answer": "Paris", "aliases": [],
            "text": {"A::0": "The capital is Paris.", "B::1": "It is old.", "C::0": "Paris again."}}
    assert answer_in({"A::0", "C::0"}, data, True) is True
    assert answer_in({"B::1", "C::0"}, data, True) is False
    assert answer_in({"B::1", "C::0"}, data, False) is True
    assert answer_in({"A::0"}, dict(data, answer="yes"), True) is None


def test_intervention_contexts():
    import pandas as pd
    from src.eval.interventions import build_contexts, run_arms, summarize_frames
    from src.serving.runner_mlx import GenMetrics
    from src.types import Chunk, Example

    chunks = [Chunk("A::0", "Book X was written by Author Y."),
              Chunk("A::1", "It sold well."),
              Chunk("B::0", "Author Y attended Some University."),
              Chunk("C::0", "Some University is old."),
              Chunk("D::0", "Author Y attended Some University."),   # copy of a gold text
              Chunk("E::0", "Nothing about books here."),
              Chunk("A::0", "Book X was written by Author Y.")]     # repeated id
    ex = Example(id="q", question="Which university did the author of Book X attend?",
                 answer="Some University", hops=2, chunks=chunks,
                 gold_chunk_ids=["A::0", "B::0"])
    ctx = build_contexts(ex, k=5)
    ids = {a: [c.chunk_id for c in cs] for a, cs in ctx.items()}
    assert ids["gold"] == ["A::0", "B::0"]
    assert ids["answer_only"] == ["B::0"] and ids["bridge_only"] == ["A::0"]
    # no sentence of a gold paragraph, no copy of a gold text
    assert ids["distractors"] == ["C::0", "E::0"]
    assert ids["distractors"] == [c.chunk_id for c in build_contexts(ex, k=2)["distractors"]]

    yn = Example(id="y", question="Same country?", answer="yes", hops=2, chunks=chunks,
                 gold_chunk_ids=["A::0", "B::0"])
    assert set(build_contexts(yn, k=5)) == {"gold", "distractors"}
    one = Example(id="o", question="q", answer="Some University", hops=2, chunks=chunks,
                  gold_chunk_ids=["B::0"])          # every gold chunk carries the answer
    assert "answer_only" not in build_contexts(one, k=5)

    class FakeGen:
        def generate(self, prompt, max_tokens=None):
            assert "Answer the question using only the context" in prompt
            right = "attended Some University" in prompt
            return ("Some University" if right else "dunno") + "\nmore", GenMetrics(
                tokens_per_s=1.0, ttft_s=0, peak_memory_mb=1.0, completion_tokens=2,
                prompt_tokens=7)
    rows, traces = run_arms(ex, ctx, FakeGen())
    by = {r["arm"]: r for r in rows}
    assert [r["arm"] for r in rows] == ["gold", "answer_only", "bridge_only", "distractors"]
    assert by["gold"]["em"] == 1 and by["answer_only"]["em"] == 1
    assert by["bridge_only"]["em"] == 0 and by["distractors"]["em"] == 0
    assert by["answer_only"]["answer_in_ctx"] == 1 and by["bridge_only"]["answer_in_ctx"] == 0
    assert by["gold"]["n_gold_in_ctx"] == 2 and by["distractors"]["n_gold_in_ctx"] == 0
    assert traces[0]["context"] == ["A::0", "B::0"] and traces[0]["answer_pred"] == "Some University"

    qa = pd.DataFrame(rows + [dict(r, id="q2") for r in rows])
    per_arm, paired, by_bucket = summarize_frames(qa, {"q": 0, "q2": 1},
                                                  {"q": "shortcut", "q2": "(wrong)"})
    assert list(per_arm.arm) == ["gold", "answer_only", "bridge_only", "distractors"]
    row = paired[(paired.a == "closed_book") & (paired.b == "gold")].iloc[0]
    assert row.n == 2 and row.em_a == 0.5 and row.em_b == 1.0 and row.only_b == 1
    assert set(by_bucket.bm25_bucket) == {"shortcut", "(wrong)"}


def test_train_mem_fold():
    """The memory's train fold is a seeded sample of every train id in file
    order: no repeats, only given ids, and the same draw for the same seed."""
    import random
    from data.folds import train_mem
    ids = [f"q{k}" for k in range(200)]
    a = train_mem(n=50, seed=13, ids=ids)
    assert a == random.Random(13).sample(ids, 50)
    assert len(set(a)) == 50 and set(a) <= set(ids)
    assert train_mem(n=50, seed=13, ids=ids) == a and train_mem(n=50, seed=14, ids=ids) != a


def test_confirm2_fold():
    """The agent's second confirmation fold is dev positions 1500-2499: the
    thousand after hotpot_confirm, disjoint from it and from exploration."""
    from data.folds import confirm2
    ids = [f"q{k}" for k in range(3000)]
    c2 = confirm2(ids)
    assert c2 == ids[1500:2500] and len(set(c2)) == 1000
    assert not set(c2) & set(ids[:1500])


def test_confirm3_folds():
    """Preregistration 5's folds: the next ids of each dev file (on musique what
    its two folds leave), disjoint from every other fold."""
    from data.folds import OUT, confirm3, musique_confirm2
    assert musique_confirm2(["a", "b", "c", "d"], ["c", "a"]) == ["b", "d"]
    ids = [f"q{k}" for k in range(5000)]
    wiki, hotpot = confirm3(ids, ids)
    assert wiki == ids[1500:2500] and hotpot == ids[2500:4500]
    for name, n in (("2wiki_confirm2", 1000), ("hotpot_confirm3", 2000), ("musique_confirm2", 917)):
        fold = (OUT / f"{name}.txt").read_text().split()
        before = [f for f in OUT.glob("*.txt") if f.stem != name]
        assert len(set(fold)) == n and before
        assert not any(set(fold) & set(f.read_text().split()) for f in before)


def test_manifest():
    """run_all.sh --dry-run/--record lines -> one row per (file, command)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "manifest", Path(__file__).resolve().parent.parent / "scripts" / "manifest.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    T = "\t"
    dry = m.parse_lines([
        "2wiki: no data/raw/2wiki, skipped",
        f"qa{T}model{T}python -m src.eval.run_qa --config configs/bm25.yaml --ids results/folds/hotpot_explore.txt --name bm25_hotpot_dev{T}-",
        f"analyses{T}cpu{T}python -m src.eval.agent_losses --results results --out x{T}-",
        f"plots{T}cpu{T}python scripts/plots.py --results results{T}-",
    ])
    assert len(dry) == 3 and dry[0][3] is None
    rec = m.parse_lines([
        f"analyses{T}cpu{T}python -m src.eval.agent_losses --results results --out x{T}results/x_losses.csv",
        f"analyses{T}cpu{T}python -m src.eval.agent_losses --results results --out x{T}results/x_paired.csv",
        f"plots{T}cpu{T}python scripts/plots.py --results results{T}results/bm25_hotpot_dev_2x2.png",
        f"plots{T}cpu{T}python scripts/plots.py --results results{T}results/scratch_not_committed.png",
    ])
    committed = {"results/bm25_hotpot_dev_qa.csv", "results/bm25_hotpot_dev_trace.jsonl",
                 "results/bm25_hotpot_dev_2x2.png", "results/x_losses.csv",
                 "results/x_paired.csv", "results/orphan.csv"}
    rows = m.build(dry, rec, committed)
    by_file = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append(r)
    assert set(by_file) == committed                         # every committed file, nothing else
    png = by_file["results/bm25_hotpot_dev_2x2.png"]
    assert [r["stage"] for r in png] == ["qa", "plots"]      # in stage order
    assert png[0]["how"] == "by name" and png[1]["how"] == "observed"
    qa = by_file["results/bm25_hotpot_dev_qa.csv"][0]
    assert qa["config"] == "configs/bm25.yaml" and qa["ids"] == "results/folds/hotpot_explore.txt"
    assert by_file["results/x_paired.csv"][0]["how"] == "observed"
    assert by_file["results/orphan.csv"][0]["how"] == "not in run_all.sh"
    assert m.by_name("python -m src.memory.lookalike natural --records r --dataset hotpot "
                     "--dense-neighbours --out-dir results",
                     {"results/hotpot_lookalike_dense_pairs.csv", "results/hotpot_lookalike_pairs.csv"}) \
        == ["results/hotpot_lookalike_dense_pairs.csv"]
    assert m.by_name("python -m src.memory.arms --records r --dataset musique_mac "
                     "--out-dir results/arms_foldsplit",
                     {"results/arms_foldsplit/musique_mac_arms_routed.csv",
                      "results/musique_mac_arms_routed.csv"}) \
        == ["results/arms_foldsplit/musique_mac_arms_routed.csv"]
    assert m.by_name("python -m src.memory.stream --records r --dataset hotpot --no-qtype",
                     {"results/hotpot_stream_noqtype.csv", "results/hotpot_stream.csv"}) \
        == ["results/hotpot_stream_noqtype.csv"]
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:          # an earlier manifest's observed rows
        old = Path(tmp) / "manifest.csv"
        old.write_text("file,stage,kind,how,command,config,ids,sha256\n"
                       "results/x_losses.csv,analyses,cpu,observed,python -m a,,,0\n"
                       "results/q.csv,qa,model,by name,python -m b,,,0\n")
        kept = m.observed_from_manifest(old)
        assert kept == [("analyses", "cpu", "python -m a", "results/x_losses.csv")]
        assert m.observed_from_manifest(Path(tmp) / "missing.csv") == []
        assert m.observed_from_manifest(old, {"python -m c"}) == []   # no longer run
        assert m.observed_from_manifest(old, {"python -m a"}) == kept
        both = m.build(dry, kept + rec, committed)
        assert {r["command"] for r in both if r["file"] == "results/x_losses.csv"} \
            == {"python -m a", "python -m src.eval.agent_losses --results results --out x"}
    assert m.by_name("python -m src.eval.interventions summarize --name y", {"results/y_qa.csv"}) == []
    assert m.by_name("python -m src.eval.interventions run --config c --name y",
                     {"results/y_qa.csv", "results/y_2x2.png"}) == ["results/y_qa.csv"]
    # the rules added for the 2wiki analyses, the composed runs and the twin stream
    assert m.by_name("python -m src.memory.stream --records r --dataset hotpot --twin-records t",
                     {"results/hotpot_stream.csv", "results/hotpot_twin_stream.csv",
                      "results/hotpot_twin_stream_revisions.csv"}) \
        == ["results/hotpot_twin_stream.csv", "results/hotpot_twin_stream_revisions.csv"]
    assert m.by_name("python -m src.eval.agent_moves --results results --out n_moves --pair a b c",
                     {"results/n_moves_by_place.csv"}) == ["results/n_moves_by_place.csv"]
    assert m.by_name("python -m src.eval.corpus_recall --results results --out cr",
                     {"results/cr.csv"}) == ["results/cr.csv"]
    assert m.by_name("python -m src.eval.compose --results results --base a --arm b --plan more --out c",
                     {"results/c_qa.csv", "results/c_trace.jsonl"}) \
        == ["results/c_qa.csv", "results/c_trace.jsonl"]
    assert m.by_name("python -m src.eval.compose --results results --touched a --out c", {"results/c_qa.csv"}) == []
    folds = {"results/folds/2wiki_explore.txt", "results/folds/2wiki_confirm.txt",
             "results/folds/2wiki_confirm2.txt"}
    assert m.by_name("python -m data.folds", folds) \
        == ["results/folds/2wiki_explore.txt", "results/folds/2wiki_confirm.txt"]
    assert m.by_name("python -m data.folds --confirm3", folds) == ["results/folds/2wiki_confirm2.txt"]
    assert m.by_name("python -m data.folds --train-hard", folds) == []
    # a command observed here is credited by name with what it did not write here
    dry2 = m.parse_lines([f"data{T}cpu{T}python -m data.folds{T}-"])
    rec2 = m.parse_lines([f"data{T}cpu{T}python -m data.folds{T}results/folds/hotpot_explore.txt"])
    rows2 = m.build(dry2, rec2, {"results/folds/hotpot_explore.txt", "results/folds/2wiki_explore.txt"})
    assert [(r["file"], r["how"]) for r in rows2] == [
        ("results/folds/2wiki_explore.txt", "by name"), ("results/folds/hotpot_explore.txt", "observed")]


def test_readme_draft():
    """readme_draft: one row per match or stop, every file read is listed,
    and a sentence whose direction fails stops the script."""
    import importlib.util
    import tempfile
    spec = importlib.util.spec_from_file_location(
        "readme_draft", Path(__file__).resolve().parent.parent / "scripts" / "readme_draft.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "t.csv").write_text("run,em\na,0.5\nb,0.25\nb,0.75\n")
        R = m.Results(d)
        assert R.row("t.csv", run="a")["em"] == "0.5"
        for bad in ({"run": "b"}, {"run": "c"}):
            try:
                R.row("t.csv", **bad)
                raise AssertionError("expected one row")
            except SystemExit:
                pass
        assert R.used == ["t.csv"]
    try:
        m.check(False, "x")
        raise AssertionError("check must stop")
    except SystemExit:
        pass
    assert m.table(["a", "b"], [[1, 2]]).splitlines() == ["| a | b |", "|---|---|", "| 1 | 2 |"]
    assert (m.sd("0.0291"), m.ci("-0.0001", "0.056"), m.pv("0.0")) == ("+0.029", "[-0.000, +0.056]", "< 1e-4")
    # rounds 5 and 6 on hotpot: one row per pooled pair, and B11 moving
    # ircot off level stops the script
    with tempfile.TemporaryDirectory() as d:
        both = lambda run: f"{run}_explore+{run}_train_hard"  # noqa: E731
        head = "base,arm,n,em_base,em_arm,d_em,d_em_lo,d_em_hi,lost,won,p,gen_calls_base,gen_calls_arm\n"
        row = lambda b, a, lo, hi: f"{both(b)},{both(a)},1000,0.5,0.52,0.02,{lo},{hi},5,25,0.01,3,8\n"  # noqa: E731
        (Path(d) / "agent_dev6_hotpot_pooled_paired.csv").write_text(
            head + row(m.A4, m.A5, 0.001, 0.02) + row(m.A4, m.A6, 0.005, 0.03))
        for ircot_lo in (-0.01, 0.002):
            (Path(d) / "ircot_dev6_hotpot_pooled_paired.csv").write_text(
                head + row(m.IT_, m.ITC, ircot_lo, 0.01) + row(m.IT_, m.A6, 0.02, 0.07)
                + row(m.ITC, m.A6, 0.02, 0.08))
            try:
                rows = m.dev6_rows(m.Results(d))
                assert ircot_lo < 0 and len(rows) == 5 and rows[1][4] == "+0.020 [+0.005, +0.030]"
            except SystemExit:
                assert ircot_lo > 0
    # the confirmation's runs are pooled over both folds by id, and an id
    # in both folds stops the script
    with tempfile.TemporaryDirectory() as d:
        rows = {"a_confirm": "id,em\nq1,1.0\nq2,0.0\nq3,1.0\n", "a_confirm2": "id,em\nq4,0.0\n",
                "b_confirm": "id,em\nq1,0.0\nq2,1.0\nq3,1.0\n", "b_confirm2": "id,em\nq4,1.0\n"}
        for run, text in rows.items():
            (Path(d) / f"{run}_qa.csv").write_text(text)
        R = m.Results(d)
        assert m.pooled("a") == "a_confirm+a_confirm2"
        n, lost, won, p = m.exact_p(R, "a", "b")
        assert (n, lost, won) == (4, 1, 2) and abs(p - 1.0) < 1e-9
        (Path(d) / "a_confirm2_qa.csv").write_text("id,em\nq1,0.0\n")
        try:
            m.pooled_column(R, "a", "em")
            raise AssertionError("an id in both folds must stop")
        except SystemExit:
            pass
    # preregistration 4's split by whether the three chains agree: the vote's
    # n_answers against the agent's em, pooled over both folds
    with tempfile.TemporaryDirectory() as d:
        files = {f"{m.V3}_confirm": "id,em,n_answers\nq1,1.0,1\nq2,0.0,2\nq3,1.0,1\n",
                 f"{m.V3}_confirm2": "id,em,n_answers\nq4,0.0,3\n",
                 f"{m.A4}_confirm": "id,em\nq1,1.0\nq2,1.0\nq3,0.0\n", f"{m.A4}_confirm2": "id,em\nq4,1.0\n"}
        for run, text in files.items():
            (Path(d) / f"{run}_qa.csv").write_text(text)
        ag = m.vote_agreement(m.Results(d))
        assert ag[True] == (2, 1.0, 0.5, 1, 0) and ag[False] == (2, 0.0, 1.0, 0, 2)


def test_sample_seed():
    """sample_seed: same run seed and prompt give the same value, a different
    prompt or seed another, and it fits mlx's 64-bit seed."""
    from src.serving.runner_mlx import sample_seed
    a = sample_seed(13, "who wrote it?")
    assert a == sample_seed(13, "who wrote it?")
    assert a != sample_seed(13, "who wrote it")
    assert a != sample_seed(14, "who wrote it?")
    for seed in (0, 13, 2 ** 40):
        assert 0 <= sample_seed(seed, "x") < 2 ** 64


def test_vote():
    """vote: the answer with strictly most votes wins (after normalization),
    run 0 stands on ties, the row and trace are the chosen run's, costs are
    summed over the runs, and runs on different ids raise."""
    import tempfile
    from src.eval.vote import read_run, vote, write_run

    def run(name, answers):
        rows = {f"q{i}": {"id": f"q{i}", "answer_pred": a, "em": "1.0", "f1": "1.0",
                          "gen_calls": "3", "latency_s": "1.5", "prompt_tokens": "100",
                          "reasoning_tokens": "10", "ttft_s": "0.5"}
                for i, a in enumerate(answers)}
        traces = {i: {"id": i, "from": name} for i in rows}
        return name, rows, traces

    def chosen(answers):
        rows, traces = vote([run(f"r{k}", [a]) for k, a in enumerate(answers)])
        return rows["q0"], traces["q0"]

    row, tr = chosen(["Paris", "Paris", "Paris"])           # unanimous
    assert row["from_run"] == "r0" and row["votes"] == 3 and row["n_answers"] == 1
    row, tr = chosen(["Paris", "Rome", "Rome"])             # 2-1 against run 0
    assert row["from_run"] == "r1" and row["votes"] == 2 and row["n_answers"] == 2
    assert tr["from"] == "r1"
    row, _ = chosen(["Paris", "Rome", "Oslo"])              # all different: run 0
    assert row["from_run"] == "r0" and row["votes"] == 1 and row["n_answers"] == 3
    row, _ = chosen(["Paris", "Rome", "Rome", "Paris"])     # tie: run 0
    assert row["from_run"] == "r0" and row["votes"] == 2
    row, _ = chosen(["Paris", "The Beatles", "beatles"])    # one answer after normalizing
    assert row["from_run"] == "r1" and row["votes"] == 2 and row["n_answers"] == 2
    row, _ = chosen(["Paris", "", "  "])                    # empty is an answer too
    assert row["from_run"] == "r1" and row["votes"] == 2
    assert row["gen_calls"] == 9 and row["prompt_tokens"] == 300
    assert row["reasoning_tokens"] == 30 and abs(row["latency_s"] - 4.5) < 1e-9
    assert row["ttft_s"] == "0.5"

    a, b = run("a", ["x", "y"]), run("b", ["x"])
    try:
        vote([a, b])
        raise AssertionError("different ids went through")
    except AssertionError as e:
        assert "same ids" in str(e)

    with tempfile.TemporaryDirectory() as d:                # written files read back
        rows, traces = vote([a, run("c", ["x", "z"]), run("e", ["q", "y"])])
        write_run(d, "v", rows, traces)
        _, back, back_tr = read_run(d, "v")
        assert list(back) == ["q0", "q1"] and back["q1"]["from_run"] == "a"
        assert back_tr["q0"]["from"] == "a"


def test_agent_hops():
    """agent_hops: how far the lookups got along a MuSiQue decomposition."""
    from src.eval import agent_hops as H

    path = [("Kevin Drew", "p1::Darlings"), ("Toronto", "p2::Kevin Drew"), ("Casa Loma", "p3::Casa Loma")]
    golds = ["Casa Loma"]

    def trace(plan, answers, shown, kept, notebook, retrieved):
        steps = [{"role": "planner", "plan": plan}]
        for k, (q, a) in enumerate(zip(plan, answers)):
            steps.append({"role": "subagent", "sub": k, "shown": shown[k], "kept": kept[k]})
            steps.append({"role": "subagent", "sub": k, "sub_question": q.replace("#1", "X"),
                          "planned": q, "sub_answer": a, "kept": kept[k]})
        return {"steps": steps, "notebook": notebook,
                "hops": [{"retrieved": r} for r in retrieved]}

    two = ["In which city was the performer of Darlings formed?", "What is the castle in #1?"]
    # one lookup answers two hops; the second reaches the last: reached_all
    t = trace(two, ["Toronto, Ontario", "Casa Loma"], [["p2::Kevin Drew"], ["p3::Casa Loma"]],
              [["p2::Kevin Drew"], ["p3::Casa Loma"]], ["p2::Kevin Drew", "p3::Casa Loma"],
              [["p2::Kevin Drew"], ["p3::Casa Loma"]])
    R, front, by = H.walk(t, golds, path)
    assert (R, front, by) == (3, "reached_all", [None, 0, 1])
    # the answer inside the gold string is not a match, a non-answer never is
    assert H.reached_by(trace(["Who?"], ["Drew"], [[]], [[]], [], [[]]), ["Kevin Drew"]) is None
    assert H.reached_by(trace(["Who?"], ["no"], [[]], [[]], [], [[]]), ["no"]) is None
    # a one-lookup plan that ends at an intermediate answer: stopped, no frontier lookup
    one = trace(["Who performed Darlings?"], ["Kevin Drew"], [["p1::Darlings", "p2::Kevin Drew"]],
                [["p1::Darlings"]], ["p1::Darlings"], [["p1::Darlings", "p2::Kevin Drew"]])
    R, front, by = H.walk(one, golds, path)
    assert (R, front) == (1, "stopped")
    assert H.frontier(one, path, R, by) == (None, "none", "other", False)
    # the second lookup was shown hop 2's paragraph, kept it, answered otherwise and was pasted
    three = two[:1] + ["Where was #1 formed?", "What is the castle in #2?"]
    t = trace(three, ["Kevin Drew", "Montreal", "Olympic Stadium"],
              [["p1::Darlings"], ["p2::Kevin Drew"], ["p3::Casa Loma"]],
              [["p1::Darlings"], ["p2::Kevin Drew"], []], ["p1::Darlings", "p2::Kevin Drew"],
              [["p1::Darlings"], ["p2::Kevin Drew"], ["p3::Casa Loma"]])
    R, front, by = H.walk(t, golds, path)
    assert (R, front) == (1, "kept") and H.frontier(t, path, R, by) == (1, "other", "frontier", True)
    # not kept, and not retrieved
    t2 = dict(t, notebook=["p1::Darlings"], steps=[dict(s, kept=[]) if s.get("sub") == 1 else s
                                                    for s in t["steps"]])
    assert H.walk(t2, golds, path)[1] == "not_kept"
    t3 = dict(t2, hops=[{"retrieved": ["p1::Darlings"]}],
              steps=[dict(s, shown=[]) if "shown" in s else s for s in t2["steps"]])
    assert H.walk(t3, golds, path)[1] == "not_retrieved"
    assert H.frontier(t3, path, 1, [0, None, None])[2] == "not_shown"
    # the reply is an intermediate hop's answer
    assert H.pred_bridge("Kevin Drew", golds, path) and not H.pred_bridge("Casa Loma, Toronto", golds, path)

    # the tables add up over a toy run
    texts = {"p1::Darlings": "Darlings is by Kevin Drew.", "p2::Kevin Drew": "Drew formed a band in Toronto.",
             "p3::Casa Loma": "Casa Loma is a castle in Toronto."}
    paths = {"a": ("q", golds, path, texts), "b": ("q", golds, path, texts)}
    rows = {"a": {"em": "0.0", "answer_pred": "Kevin Drew", "qtype": "3hop1"},
            "b": {"em": "1.0", "answer_pred": "Casa Loma", "qtype": "3hop1"}}
    full = trace(two, ["Toronto", "Casa Loma"], [["p2::Kevin Drew"], ["p3::Casa Loma"]],
                 [["p2::Kevin Drew"], ["p3::Casa Loma"]], ["p2::Kevin Drew", "p3::Casa Loma"],
                 [["p2::Kevin Drew"], ["p3::Casa Loma"]])
    out, front, plan, lead, by_hop = H.run(rows, {"a": one, "b": full}, paths, {"a": one, "b": one})
    allrow = front[-1]
    assert allrow["wrong"] == 1 and allrow["stopped"] == 1 and allrow["right_reached_all"] == 1
    assert allrow["bridge_stopped"] == 1 and out[0]["pred_bridge"] == 1
    assert lead[0]["front"] == "stopped" and lead[0]["one_lookup"] == 1 and lead[-1]["wrong"] == 1
    assert [r["answered"] for r in by_hop] == [0.5, 0.5, 0.5]
    assert [r["base_retrieved"] for r in by_hop] == [1.0, 1.0, 0.0]
    assert H.bridge_rows([("r", rows)], paths)[-1] == {"run": "r", "hops": "all", "n": 2, "wrong": 1,
                                                        "pred_bridge": 1}


def test_agent_hop_reads():
    """agent_hop_reads: a wrong read on MuSiQue set against the gold hops."""
    from src.eval import agent_hop_reads as R

    path = [("Kevin Drew", "p1::Darlings"), ("Toronto", "p2::Kevin Drew"), ("Casa Loma", "p3::Casa Loma")]
    golds = ["Casa Loma"]
    texts = {"p1::Darlings": "Darlings is by Kevin Drew.", "p2::Kevin Drew": "Drew formed a band in Toronto.",
             "p3::Casa Loma": "Casa Loma is a castle in Toronto, near Spadina House.",
             "p4::Other": "Fort York is in Toronto."}
    # reply classes: part of the gold, the latest hop answer held, neither
    assert R.reply_class("Loma", golds, path) == ("part_gold", 0)
    assert R.reply_class("Kevin Drew of Toronto", golds, path) == ("hop_answer", 2)
    assert R.reply_class("Spadina House", golds, path) == ("other", 0)

    def trace(notebook, retrieved, answers):
        steps = [{"role": "planner", "plan": ["q"] * len(answers)}]
        steps += [{"role": "subagent", "sub": k, "sub_question": "q", "planned": "q", "sub_answer": a}
                  for k, a in enumerate(answers)]
        return {"steps": steps, "notebook": notebook, "hops": [{"retrieved": retrieved}]}
    everything = ["p1::Darlings", "p2::Kevin Drew", "p3::Casa Loma", "p4::Other"]
    t = trace(["p2::Kevin Drew", "p3::Casa Loma"], everything, ["Kevin Drew", "Casa Loma"])
    # the reply's string is in the answer's paragraph, an earlier hop's, another read one, unread, none
    assert R.reply_source("Spadina House", path, t, texts) == "answer_para"
    assert R.reply_source("band", path, t, texts) == "hop_para"
    assert R.reply_source("Fort York", path, dict(t, notebook=["p3::Casa Loma", "p4::Other"]),
                          texts) == "other_read"
    assert R.reply_source("Fort York", path, t, texts) == "retrieved_only"
    assert R.reply_source("Paris", path, t, texts) == "none"
    # the last lookup: repeated by the reply, holding the gold; no lookups in a mode
    assert R.last_lookup("Casa Loma castle", golds, t) == (False, True)
    assert R.last_lookup("Casa Loma", golds, {"steps": []}) == (None, None)

    # only wrong answers with the gold string read are counted
    paths = {i: ("q", golds, path, texts) for i in "abc"}
    rows = {"a": {"em": "0.0", "answer_pred": "Toronto"}, "b": {"em": "1.0", "answer_pred": "Casa Loma"},
            "c": {"em": "0.0", "answer_pred": "Spadina House"}}
    traces = {"a": t, "b": t, "c": dict(t, notebook=["p2::Kevin Drew"],
                                        hops=[{"retrieved": ["p1::Darlings", "p2::Kevin Drew"]}])}
    f = R.facts("r", rows, traces, paths)
    assert [r["id"] for r in f] == ["a"]
    assert (f[0]["reply"], f[0]["hop"], f[0]["source"], f[0]["answer_read"], f[0]["read_pos"]) == \
        ("hop_answer", 2, "answer_para", 1, 2)
    allrow = R.reply_table(f)[-1]
    assert allrow["hops"] == "all" and allrow["wrong_read"] == 1 and allrow["hop2"] == 1
    assert allrow["answer_para_hop_answer"] == 1 and allrow["repeats_last"] == 0 and allrow["last_right"] == 1


def test_agent_hop_misses():
    """agent_hop_misses: a never-retrieved MuSiQue answer by what the searches asked."""
    from src.eval import agent_hop_misses as M

    path = [("Kevin Drew", "p1::Darlings"), ("Toronto", "p2::Kevin Drew"), ("Casa Loma", "p3::Casa Loma")]
    golds = ["Casa Loma"]
    texts = {"p1::Darlings": "Darlings is by Kevin Drew.", "p2::Kevin Drew": "Drew formed a band in Toronto.",
             "p3::Casa Loma": "Casa Loma is a castle in Toronto.", "p4::Other": "Fort York is a fort."}

    def trace(plan, answers, queries, retrieved=("p1::Darlings", "p2::Kevin Drew")):
        """queries: per lookup, its first and (optionally) second search."""
        steps = [{"role": "planner", "plan": plan}]
        for k, (q, a) in enumerate(zip(plan, answers)):
            for x in queries[k]:
                steps.append({"role": "subagent", "sub": k, "query": x, "shown": [], "kept": []})
            steps.append({"role": "subagent", "sub": k, "sub_question": queries[k][0],
                          "planned": q, "sub_answer": a, "kept": []})
        return {"steps": steps, "notebook": [], "hops": [{"query": "", "retrieved": list(retrieved)}]}

    # a search named the bridge and the answer's paragraph never came up: asked, first search
    t = trace(["Who made Darlings?", "Where did #1 form?", "What castle is in #2?"],
              ["Kevin Drew", "Toronto", "Fort York"],
              [["Who made Darlings?"], ["Where did Kevin Drew form?"], ["What castle is in Toronto?"]])
    assert M.asked_class(t, golds, path, texts) == "asked"
    assert M.bridge_where(M.agent_queries(t), "Toronto") == "first_search"
    # named only by a second search
    t2 = trace(["Who made Darlings?", "What castle is in #1's city?"], ["Kevin Drew", "Fort York"],
               [["Who made Darlings?"], ["What castle is in Kevin Drew's city?", "castles Toronto"]])
    assert M.bridge_where(M.agent_queries(t2), "Toronto") == "second_only"
    assert M.last_search2(t2, path) == ("new_terms", 1, 0)
    # the bridge reached by the last lookup and never searched: stopped
    t3 = trace(["Where was the performer of Darlings formed?"], ["Toronto"],
               [["Where was the performer of Darlings formed?", "performer of Darlings"]])
    assert M.asked_class(t3, golds, path, texts) == "stopped"
    assert M.last_search2(t3, path) == ("narrower", 0, 0)
    # reached by an earlier lookup, the next one asked something else: reached
    t4 = trace(["Where was the performer of Darlings formed?", "Who founded the band?"],
               ["Toronto", "Kevin Drew"],
               [["Where was the performer of Darlings formed?"], ["Who founded the band?", "Kevin Drew band"]])
    assert M.asked_class(t4, golds, path, texts) == "reached"
    assert M.last_search2(t4, path) == ("new_terms", 0, 1)  # the second search holds hop 1's answer
    # a wrong entity pasted on, and nothing pasted
    t5 = trace(["Who made Darlings?", "Where did #1 form?"], ["Feist", "Montreal"],
               [["Who made Darlings?"], ["Where did Feist form?"]])
    assert M.asked_class(t5, golds, path, texts) == "pasted_wrong"
    t6 = trace(["Who made Darlings?", "What castles are there?"], ["Feist", "Fort York"],
               [["Who made Darlings?"], ["What castles are there?"]])
    assert M.asked_class(t6, golds, path, texts) == "no_bridge"
    assert M.last_search2(t6, path) == ("none", 0, 0)
    # the gold string in no paragraph of the pool
    assert M.asked_class(t, ["Spadina House"], path, texts) == "not_in_pool"
    # a title is named when all its words (without a parenthesis) are in the query
    assert M.names_title("castle Casa Loma Toronto", "p3::Casa Loma (castle)")
    assert not M.names_title("castle in Toronto", "p3::Casa Loma")

    # only wrong answers never retrieved are rows; the table counts places for every question
    paths = {i: ("q", golds, path, texts) for i in "abc"}
    rows = {"a": {"em": "0.0", "answer_pred": "Fort York"}, "b": {"em": "1.0", "answer_pred": "Casa Loma"},
            "c": {"em": "0.0", "answer_pred": "Fort York"}}
    found = trace(["Where was the performer of Darlings formed?"], ["Toronto"],
                  [["castle in Toronto"]], retrieved=("p2::Kevin Drew", "p3::Casa Loma"))
    traces = {"a": t3, "b": found, "c": found}
    base = {"a": {"hops": [{"query": "castle in Toronto", "retrieved": ["p2::Kevin Drew"]}]},
            "b": found, "c": found}
    f = M.facts(rows, traces, paths, rows, base)
    assert [r["id"] for r in f] == ["a"]
    assert (f[0]["asked"], f[0]["where"], f[0]["base_place"], f[0]["base_named"]) == \
        ("stopped", "never", "not_retrieved", 1)
    allrow = M.asked_table(f, rows, traces, paths, rows, base)[-1]
    assert allrow["hops"] == "all" and allrow["never"] == 1 and allrow["stopped"] == 1
    assert allrow["n_right"] == 1 and allrow["named_right"] == 1.0 and allrow["n_in_context"] == 1
    assert allrow["named_not_retrieved"] == 0.0 and allrow["base_named_not_retrieved"] == 1.0


def test_agent_hop_drops():
    """agent_hop_drops: a dropped MuSiQue answer by who was shown it and what was asked."""
    from src.eval import agent_hop_drops as D

    path = [("Kevin Drew", "p1::Darlings"), ("Toronto", "p2::Kevin Drew"), ("Casa Loma", "p3::Casa Loma")]
    golds = ["Casa Loma"]
    texts = {"p1::Darlings": "Darlings is by Kevin Drew.", "p2::Kevin Drew": "Drew formed a band in Toronto.",
             "p3::Casa Loma": "Casa Loma is a castle in Toronto.", "p4::Other": "Fort York is a fort.",
             "p5::Castles": "Casa Loma and Fort York are visited."}

    def trace(plan, subs, notebook, reply=None):
        """subs: per lookup (as asked, answer, [(shown, kept) per search])."""
        steps = [{"role": "planner", "question": "q", "plan": plan,
                  "reply": reply or "\n".join(f"{k + 1}. {p}" for k, p in enumerate(plan))}]
        hops = []
        for k, (asked, answer, searches) in enumerate(subs):
            for shown, kept in searches:
                steps.append({"role": "subagent", "sub": k, "query": asked, "shown": shown, "kept": kept})
                hops.append({"query": asked, "retrieved": shown})
            steps.append({"role": "subagent", "sub": k, "sub_question": asked, "planned": plan[k],
                          "sub_answer": answer, "kept": [c for _, kp in searches for c in kp]})
        return {"steps": steps, "notebook": notebook, "hops": hops, "stop_reason": ""}

    # the right chain, and the last lookup shown the answer's paragraph second and keeping another
    plan = ["Who made Darlings?", "Where did #1 form?", "What castle is in #2?"]
    t = trace(plan, [("Who made Darlings?", "Kevin Drew", [(["p1::Darlings"], ["p1::Darlings"])]),
                     ("Where did Kevin Drew form?", "Toronto", [(["p2::Kevin Drew"], ["p2::Kevin Drew"])]),
                     ("What castle is in Toronto?", "Fort York", [(["p4::Other", "p3::Casa Loma"], ["p4::Other"])])],
              ["p1::Darlings", "p2::Kevin Drew", "p4::Other"])
    assert D.holder_role({"p3::Casa Loma", "p5::Castles"}, path) == "answer_para"
    assert D.holder_role({"p5::Castles"}, path) == "other_para"
    assert D.shown_where(t, {"p3::Casa Loma"}) == "last" and D.shown_where(t, {"p1::Darlings"}) == "earlier"
    assert D.shown_where(t, {"p5::Castles"}) == "none"
    subs = t["steps"]
    last = [s for s in subs if "sub_answer" in s][-1]
    assert D.asked_kind(last, path) == "bridge_named" and D.answer_kind(last, golds, path) == "other"
    assert D.chain_break(t, golds, path) == ("intact", 2, "not_kept")
    assert D.best_pos(t, 2, {"p3::Casa Loma"}) == 2
    # a wrong first answer pasted on: pasted_other, pasted_wrong; the bridge in a shorter form
    t2 = trace(plan[:2], [("Who made Darlings?", "Feist", [(["p1::Darlings"], [])]),
                          ("Where did Feist form?", "Montreal", [(["p3::Casa Loma"], [])])], [])
    s2 = [s for s in t2["steps"] if "sub_answer" in s]
    assert D.asked_kind(s2[1], path) == "pasted_other" and D.chain_break(t2, golds, path)[0] == "pasted_wrong"
    assert D.bridge_part({"sub_question": "What castle is in Toronto?"}, path) is False
    assert D.bridge_part({"sub_question": "castle in old Toronto town"}, [("Toronto Ontario", "x"), ("y", "z")])
    # one lookup ending on the bridge: unfilled, a hop's answer, stopped
    t3 = trace(["Where was the performer of Darlings formed?"],
               [("Where was the performer of Darlings formed?", "Toronto",
                 [(["p2::Kevin Drew", "p3::Casa Loma"], ["p2::Kevin Drew"])])], ["p2::Kevin Drew"])
    s3 = [s for s in t3["steps"] if "sub_answer" in s][0]
    assert D.asked_kind(s3, path) == "unfilled" and D.answer_kind(s3, golds, path) == "hop_answer"
    assert D.chain_break(t3, golds, path)[0] == "stopped"
    assert D.answer_kind({"sub_question": "Which castle?", "sub_answer": "not provided"}, golds, path) == \
        "non_answer"
    assert D.answer_kind({"sub_question": "Which castle?", "sub_answer": "the Casa Loma"}, golds, path) == "gold"
    # the plan's reply cut to fewer lookups; lookups that never use each other
    assert D.chain_break(dict(t3, steps=[dict(t3["steps"][0], reply="1. a\n2. b")] + t3["steps"][1:]),
                         golds, path)[0] == "cut"
    t4 = trace(["Who made Darlings?", "What castles are there?"],
               [("Who made Darlings?", "Kevin Drew", [(["p1::Darlings"], ["p1::Darlings"])]),
                ("What castles are there?", "Fort York", [(["p3::Casa Loma"], [])])], ["p1::Darlings"])
    assert D.chain_break(t4, golds, path)[0] == "no_chain"
    assert D.long_gold(["consisting largely of war veterans"]) and not D.long_gold(["Casa Loma", "a b c d e"])

    # only dropped wrong answers are rows; the keep table reads every question
    paths = {i: ("q", golds, path, texts) for i in "abcd"}
    rows = {"a": {"em": "0.0", "answer_pred": "Fort York"}, "b": {"em": "1.0", "answer_pred": "Casa Loma"},
            "c": {"em": "0.0", "answer_pred": "Toronto"}, "d": {"em": "0.0", "answer_pred": "x"}}
    kept = trace(plan, [("Who made Darlings?", "Kevin Drew", [(["p1::Darlings"], ["p1::Darlings"])]),
                        ("Where did Kevin Drew form?", "Toronto", [(["p2::Kevin Drew"], ["p2::Kevin Drew"])]),
                        ("What castle is in Toronto?", "Casa Loma", [(["p3::Casa Loma"], ["p3::Casa Loma"])])],
                 ["p3::Casa Loma"])
    never = trace(["Who made Darlings?"], [("Who made Darlings?", "Feist", [(["p1::Darlings"], [])])], [])
    traces = {"a": t, "b": kept, "c": t3, "d": never}
    base = {i: kept for i in "abcd"}
    f = D.facts(rows, traces, paths, rows, base)
    assert [r["id"] for r in f] == ["a", "c"]
    assert (f[0]["holder"], f[0]["shown"], f[0]["asked"], f[0]["kept"], f[0]["deciding"], f[0]["pos"]) == \
        ("answer_para", "last", "bridge_named", "other", 3, 2)
    assert (f[1]["asked"], f[1]["break"], f[1]["answer"], f[1]["reply_repeats"], f[1]["base_place"]) == \
        ("unfilled", "stopped", "hop_answer", 1, "in_context")
    allrow = D.by_table(f)[-1]
    assert allrow["hops"] == "all" and allrow["dropped"] == 2 and allrow["asked_unfilled"] == 1
    assert allrow["break_stopped"] == 1 and allrow["one_lookup"] == 1 and allrow["base_in_context"] == 2
    keep = {(r["outcome"], r["pos"]): r for r in D.keep_table(rows, traces, paths)}
    assert keep[("right", "1")]["kept"] == 1 and keep[("wrong", "2-3")]["n"] == 1
    assert keep[("all", "all")]["n"] == 2 and keep[("all", "all")]["kept_share"] == 0.5


def test_agent_hop_plans():
    """agent_hop_plans: the plan's #k graph against MuSiQue's gold graph."""
    from src.eval import agent_hop_plans as P

    chain3 = ["Who made Darlings?", "Where did #1 form?", "What castle is in #2?"]
    join3 = ["Where was A born?", "Where was B born?", "What separates #1 and #2?"]
    assert P.gold_graph(chain3) == ((), (0,), (1,)) and P.gold_graph(join3) == ((), (), (0, 1))
    # a #k that points at itself, forward or past the plan is dropped
    assert P.plan_graph(["Who is #1?", "What of #3?", "And #1 and #9?"]) == ((), (), (0,))
    assert P.depth(((), (0,), (1,))) == 3 and P.depth(((), (), (0, 1))) == 2 and P.depth(()) == 0
    # the same graph up to the order of the lookups
    assert P.same_graph(((), (), (0, 1)), ((), (), (1, 0)))
    assert P.same_graph(((), (0,), (), (1, 2)), ((), (), (1,), (0, 2)))
    assert not P.same_graph(((), (0,), (1,)), ((), (), (0, 1)))
    gold = P.gold_graph(chain3)
    assert P.relation(((), (0,), (1,)), gold) == "same"
    assert P.relation(((), (), ()), gold) == "same_n"
    assert P.relation(((), (0,)), gold) == "short" and P.relation(((),) * 4, gold) == "long"
    assert P.depth_rel(((), (0,)), gold) == "shallower" and P.depth_rel(((), (0,), (1,)), gold) == "level"
    assert P.show(((), (0,), (0, 1))) == "-|1|1,2"
    assert P.qtype_of("3hop2__1_2_3") == "3hop2" and P.qtype_of("x", {"qtype": "2hop"}) == "2hop"

    def trace(plan, answers):
        steps = [{"role": "planner", "question": "q", "plan": plan,
                  "reply": "\n".join(f"{k + 1}. {p}" for k, p in enumerate(plan))}]
        for k, a in enumerate(answers):
            steps.append({"role": "subagent", "sub": k, "sub_question": plan[k], "planned": plan[k],
                          "sub_answer": a, "kept": []})
        return {"steps": steps, "notebook": [], "hops": [], "stop_reason": ""}

    path = [("Kevin Drew", "p1"), ("Toronto", "p2"), ("Casa Loma", "p3")]
    gold_d = {i: (["Casa Loma"], path, chain3) for i in ("3hop1__a", "3hop1__b", "3hop1__c")}
    traces = {"3hop1__a": trace(chain3, ["Kevin Drew", "Toronto", "Casa Loma"]),
              "3hop1__b": trace(["Where was the performer of Darlings formed?"], ["Toronto"]),
              "3hop1__c": trace(chain3[:2], ["Kevin Drew", "Toronto"])}
    rows = {"3hop1__a": {"em": "1.0"}, "3hop1__b": {"em": "0.0"}, "3hop1__c": {"em": "1.0"}}
    base = {"3hop1__a": {"em": "0.0"}, "3hop1__b": {"em": "0.0"}, "3hop1__c": {"em": "1.0"}}
    f = {r["id"]: r for r in P.facts(rows, traces, gold_d, base)}
    assert (f["3hop1__a"]["rel"], f["3hop1__a"]["front"], f["3hop1__a"]["plan_graph"]) == \
        ("same", "reached_all", "-|1|2")
    assert (f["3hop1__b"]["rel"], f["3hop1__b"]["depth"], f["3hop1__b"]["front"]) == \
        ("short", "shallower", "stopped")
    by_type, by_depth = P.tables(list(f.values()))
    cell = {(r["qtype"], r["rel"]): r for r in by_type}
    assert cell[("3hop1", "short")]["n"] == 2 and cell[("3hop1", "short")]["em"] == 0.5
    assert cell[("3hop1", "short")]["stopped"] == 1.0 and cell[("3hop1", "same_n")]["n"] == 0
    a = cell[("all", "all")]
    assert (a["n"], a["won"], a["lost"], a["base_em"]) == (3, 1, 0, round(1 / 3, 4))
    assert {(r["qtype"], r["depth"]): r["n"] for r in by_depth}[("3hop1", "level")] == 1


def test_agent_compare():
    """agent_compare: the read that answered, and what a wrong compare reply wrote."""
    from src.eval import agent_compare as C

    reply = "Keith Bostic: born 1961\nJerry Glanville: born 1941\n1941 is earlier, so Jerry Glanville is older.\nAnswer: Jerry Glanville"
    assert C.compare_parts(reply) == (["Keith Bostic: born 1961", "Jerry Glanville: born 1941"],
                                      "1941 is earlier, so Jerry Glanville is older.")
    assert C.compare_parts("no lines") == ([], "no lines")
    assert C.compare_kind("Jerry Glanville", ["Keith Bostic"], reply) == ("other_side", False, True)
    tie = "Xanthoceras: about 50 species\nEhretia: about 50 species\nBoth contain the same number.\n\nAnswer: Xanthoceras"
    assert C.compare_kind("Xanthoceras", ["Ehretia"], tie) == ("other_side", True, False)
    flip = "A: from Germany\nB: from Italy\nGermany and Italy are different countries.\nAnswer: no"
    assert C.compare_kind("no", ["yes"], flip)[0] == "yesno_flip"
    assert C.compare_kind("Bank of China Tower", ["yes"], flip)[0] == "other"
    form = "Virginia Woolf: born 1882\nEmma Bull: born 1954\n1882 is earlier.\nAnswer: Virginia Woolf"
    assert C.compare_kind("Virginia Woolf", ["Adeline Virginia Woolf"], form)[0] == "gold_form"
    unwritten = "Selle v. Gibb: 7th Circuit\nReynolds v. Sims: decided in 1964\nSo.\nAnswer: Reynolds v. Sims"
    assert C.compare_kind("Reynolds v. Sims", ["Hong Kong"], unwritten)[0] == "gold_unwritten"

    def trace(stop, guards=(), raw=("x",), subs=()):
        steps = [{"role": "subagent", "sub_answer": a} for a in subs]
        return {"stop_reason": stop, "guards": list(guards), "raw_outputs": list(raw), "steps": steps,
                "hops": [{"retrieved": ["T::0"]}], "notebook": ["T::0"]}
    assert C.read_source(trace("subs=2+compare", [{"where": "final"}])) == "compare"
    assert C.read_source(trace("subs=2", [{"where": "final"}])) == "guard"
    assert C.read_source(trace("subs=1+replan", [{"where": "sub"}])) == "plain"
    assert C.replanned(trace("subs=1+replan")) and not C.replanned(trace("subs=2+compare"))
    assert C.compare_reply(trace("subs=2+compare", raw=("a", reply))) == reply
    assert C.compare_reply(trace("subs=2", raw=("a", reply))) == ""

    rows = {"q1": {"em": "0.0", "answer_pred": "no", "answer_gold": "yes", "qtype": "comparison"},
            "q2": {"em": "1.0", "answer_pred": "Ehretia", "answer_gold": "Ehretia", "qtype": "comparison"},
            "q3": {"em": "0.0", "answer_pred": "Lyon", "answer_gold": "Paris", "qtype": "bridge"}}
    traces = {"q1": trace("subs=2+compare", raw=(flip,)), "q2": trace("subs=2+compare", raw=(tie,)),
              "q3": trace("subs=1")}
    row = C.compare_table("r", rows, traces)
    assert (row["n"], row["right"], row["wrong"], row["yesno_flip"], row["yesno_flip_to_no"]) == (2, 1, 1, 1, 1)

    # the read table: q3 read with the gold there and another answer, wrong in the control too
    gold = {i: (["Paris"], {"T::0": "Paris and Lyon are cities."}) for i in rows}
    titles = {i: {"T"} for i in rows}
    questions = {i: "Which city?" for i in rows}
    rows3 = {"q3": dict(rows["q3"], em="0.0"), "q4": dict(rows["q3"], answer_pred="Paris", em="1.0")}
    traces3 = {"q3": trace("subs=1", subs=("Paris",)), "q4": trace("subs=1")}
    t = C.reads_table(rows3, traces3, gold, titles, questions, control=(rows3, traces3))
    total = [r for r in t if r["source"] == "all" and r["kind"] == "all"][0]
    assert (total["n"], total["last_lookup_gold"], total["wrong_in_control"]) == (1, 1, 1)
    assert [r for r in t if r["source"] == "plain" and r["kind"] == "same_sentence"][0]["n"] == 1


if __name__ == "__main__":
    test_map_facts()
    test_build_record()
    test_minmax()
    test_hybrid_fusion()
    test_corpus_builder()
    test_corpus_indexed_once()
    test_index_texts()
    test_embedding_cache()
    test_dense_over_a_corpus()
    test_losses_over_a_corpus()
    test_corpus_configs()
    test_corpus_recall()
    test_margin_shift()
    test_answer_metrics()
    test_capped_containment()
    test_criteria_ladder()
    test_stop_audit()
    test_precision_recall()
    test_decoupling_table()
    test_wilson_ci()
    test_score_hops()
    test_parse_step()
    test_ircot_loop()
    test_closed_book()
    test_replan()
    test_compare_read()
    test_whole_pool()
    test_compose()
    test_score_row()
    test_paragraph_recall()
    test_paired_stats()
    test_illusion_buckets()
    test_intervention_contexts()
    test_train_mem_fold()
    test_confirm2_fold()
    test_confirm3_folds()
    test_manifest()
    test_readme_draft()
    test_sample_seed()
    test_vote()
    test_agent_hops()
    test_agent_hop_reads()
    test_agent_hop_misses()
    test_agent_hop_drops()
    test_agent_hop_plans()
    test_agent_compare()
    test_agent_never()
    test_agent_ends()
    test_agent_handoffs()
    test_agent_handoff_types()
    test_agent_stops()
    test_agent_known()
    test_agent_second()
    print("all good")
