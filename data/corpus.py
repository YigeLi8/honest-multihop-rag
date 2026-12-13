"""The paragraphs of every question of a dataset as one corpus (docs/plan.md, N3).

    python -m data.corpus --data data/processed/hotpotqa_dev.jsonl \
        --out data/processed/corpus_hotpotqa_dev.jsonl

One line per distinct chunk_id over all questions, {chunk_id, title,
sent_idx, text} as in the questions' own pools, the first occurrence kept, in
file order. retrieval.corpus searches this file in place of a question's own
~10 paragraphs. Every question's gold paragraphs are in it, as they are in its
own pool, so it is one corpus of every dev question's paragraphs and not
Wikipedia. Nothing in it says which sentence is gold for what: gold is read
here only to count the gold sentences another question has in other words.

The same id can come with another text in another question. On the dev set that
is 62 sentences of 54 paragraphs, each time a no-break space against a plain
one: the same tokens for both retrievers and the same string once an answer is
normalized, so which of the two is kept does not matter. The counts are
printed to show it. Ids have to name the paragraph, as hotpot's and 2wiki's
do (2wiki dev has no such conflict). musique's hold its position in the
question's own pool, and 2161 of them are different paragraphs in different
questions, so this does not fit musique.
"""
import argparse
import json


def words(text):
    """The text with its spacing made plain, no-break spaces included."""
    return " ".join(text.split())


def build(records):
    """(chunks in the order first met, counts) over a dataset's records."""
    corpus, first_seen = {}, {}
    n = {"questions": 0, "pooled": 0}
    other, reworded = set(), set()           # ids that another question has otherwise
    gold_other, gold_reworded, mixed = 0, 0, set()
    for q, d in enumerate(records):
        n["questions"] += 1
        n["pooled"] += len(d["chunks"])
        own = {}
        for c in d["chunks"]:
            cid, text = c["chunk_id"], c["text"]
            own.setdefault(cid, text)
            if cid not in corpus:
                corpus[cid] = {k: c[k] for k in ("chunk_id", "title", "sent_idx", "text")}
                if first_seen.setdefault(c["title"], q) != q:
                    mixed.add(c["title"])    # a longer version added sentences to a shorter one
            elif corpus[cid]["text"] != text:
                other.add(cid)
                if words(corpus[cid]["text"]) != words(text):
                    reworded.add(cid)
        gold = [(corpus[g]["text"], own[g]) for g in d["gold_chunk_ids"]]
        gold_other += any(a != b for a, b in gold)
        gold_reworded += any(words(a) != words(b) for a, b in gold)
    n.update(paragraphs=len(first_seen), sentences=len(corpus), other=len(other),
             reworded=len(reworded), gold_other=gold_other, gold_reworded=gold_reworded,
             mixed=len(mixed))
    return list(corpus.values()), n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/hotpotqa_dev.jsonl")
    ap.add_argument("--out", default="data/processed/corpus_hotpotqa_dev.jsonl")
    args = ap.parse_args(argv)
    with open(args.data) as f:
        chunks, n = build(map(json.loads, f))
    with open(args.out, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    print(f"{args.out}: {n['questions']} questions, {n['paragraphs']} paragraphs, "
          f"{n['sentences']} sentences ({n['pooled']} over the questions' own pools)")
    print(f"ids with another text in another question: {n['other']}, "
          f"{n['reworded']} of them by more than spacing")
    print(f"questions with a gold sentence whose text differs here: {n['gold_other']}, "
          f"{n['gold_reworded']} of them by more than spacing")
    print(f"paragraphs put together from two versions: {n['mixed']}")


if __name__ == "__main__":
    main()
