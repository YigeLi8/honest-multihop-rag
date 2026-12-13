Raw downloads go to raw/, normalized jsonl to processed/ (both gitignored).

    python -m data.download
    python -m data.prepare_hotpotqa
    python -m data.prepare_2wiki
    python -m data.prepare_beir

One record per question:

    {"id", "question", "answer", "hops",
     "chunks": [{"chunk_id": "Title::3", "title", "sent_idx", "text"}, ...],
     "gold_chunk_ids": [...],
     "gold_supporting_facts": [{"title", "sent_idx"}, ...]}

2Wiki records also carry "evidence_triples" and "reasoning_path".
`python -m data.make_twins --dataset hotpotqa` writes `hotpotqa_twins_dev.jsonl`:
copies of dev questions with the pool or one entity mention changed, ids
`<id>::twin:<kind>` plus `twin_of`, `twin_kind`, `twin_rule` and `twin_change`
(docs/plan.md, Part B, look-alike pairs).
`python -m data.corpus` writes `corpus_hotpotqa_dev.jsonl`: the paragraphs of
every dev question as one corpus, a line per distinct chunk, for
`retrieval.corpus` (docs/plan.md, N3). Its embeddings are kept beside it as
`.npy` files, made by the first process that needs them.

Gold chunk ids come from a heuristic mapping of the datasets' supporting facts
onto chunks (src/eval/gold_mapping.py); the mapping error gets measured and
reported, since every precision number downstream inherits it.
