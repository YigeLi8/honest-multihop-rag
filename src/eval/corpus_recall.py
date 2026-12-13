"""How often search alone finds the gold sentences: one corpus of every dev
question's paragraphs against a question's own pool (docs/plan.md, N3).

    python -m src.eval.corpus_recall --ids results/folds/hotpot_explore.txt \
        --out corpus_recall_hotpot_explore

No generation: the question is the query, once, and k is 10 and 20. where =
corpus searches the whole of data/corpus.py's file for every question, where =
pool the question's own ~10 paragraphs, the setting of every run before N3,
as the reference. titles = 1 indexes each sentence as "title. text"
(retrieval.index_titles), titles = 0 the sentence alone. One row per where,
titles, method and k in results/<out>.csv:

    all_gold        share of questions with every gold sentence among the k
    all_gold_para   share with a sentence of every gold paragraph among them
    gold_recall     mean share of a question's gold sentences among them

The index form every system uses under retrieval.corpus is the one with the
higher gold_recall for hybrid at k=10 over the corpus. That rule was written
on 12 Dec before any of these numbers was seen; main prints what it picks.

Everything runs on the CPU, on --threads threads, unless --device says
otherwise. The corpus's embeddings are made here when they are not beside the
corpus file yet, about 11 minutes a form on 6 threads, and only read after
that.
"""
import argparse
import csv
from pathlib import Path

from src.config import BASE, load_config
from src.eval.per_hop_precision import precision_recall
from src.eval.run_qa import load_examples, paragraph_recall, read_ids
from src.retrieval.base import get_retriever
from src.retrieval.corpus import index_corpus, index_texts

KS = (10, 20)


def recall_row(examples, found):
    """The three shares over the questions; found is a list of retrieved
    chunk ids per question, in the examples' order."""
    n = len(examples)
    all_gold = all_para = recall = 0.0
    for ex, got in zip(examples, found):
        rec = precision_recall(got, ex.gold_chunk_ids)[1]
        recall += rec
        all_gold += set(ex.gold_chunk_ids) <= set(got)
        all_para += paragraph_recall(got, ex.gold_chunk_ids)[2] == 1.0
    return {"n": n, "all_gold": all_gold / n, "all_gold_para": all_para / n,
            "gold_recall": recall / n}


def arms(hybrid):
    """hybrid holds the other two, so one index serves all three."""
    return {"bm25": hybrid.bm25, "dense": hybrid.dense, "hybrid": hybrid}


def search(cfg, examples, where, titles):
    """{(method, k): retrieved chunk ids per question} for one index form."""
    hybrid = get_retriever(cfg)
    cfg.retrieval.index_titles = titles
    if where == "corpus":
        index_corpus(hybrid, cfg)
    out = {(m, k): [] for m in arms(hybrid) for k in KS}
    for ex in examples:
        if where == "pool":
            hybrid.index(ex.chunks, index_texts(ex.chunks, titles))
        for m, r in arms(hybrid).items():
            for k in KS:
                out[m, k].append([h.chunk.chunk_id for h in r.retrieve(ex.question, k)])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/hotpotqa_dev.jsonl")
    ap.add_argument("--corpus", default="data/processed/corpus_hotpotqa_dev.jsonl")
    ap.add_argument("--ids", required=True, help="fold file with one question id per line")
    ap.add_argument("--out", required=True, help="results/<out>.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args(argv)

    import torch
    torch.set_num_threads(args.threads)
    cfg = load_config(BASE)
    cfg.retrieval.method = "hybrid"
    cfg.retrieval.corpus = args.corpus
    cfg.retrieval.dense.device = args.device
    examples = load_examples(args.data, ids=read_ids(args.ids))

    rows = []
    for where in ("pool", "corpus"):
        for titles in (False, True):
            for (m, k), found in search(cfg, examples, where, titles).items():
                rows.append({"where": where, "titles": int(titles), "method": m, "k": k,
                             **recall_row(examples, found)})
                r = rows[-1]
                print(f"{where} titles={int(titles)} {m} k={k}: all gold {r['all_gold']:.3f}  "
                      f"all gold paragraphs {r['all_gold_para']:.3f}  "
                      f"gold recall {r['gold_recall']:.3f}", flush=True)
    with open(Path(args.results) / f"{args.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(v, 4) if isinstance(v, float) else v) for c, v in r.items()})

    plain, titled = (next(r["gold_recall"] for r in rows
                          if (r["where"], r["titles"], r["method"], r["k"]) == ("corpus", t, "hybrid", 10))
                     for t in (0, 1))
    print(f"the rule (hybrid, k=10, gold recall over the corpus): sentence alone {plain:.4f}, "
          f"with titles {titled:.4f} -> index_titles: {str(titled > plain).lower()}")


if __name__ == "__main__":
    main()
