"""What each lookup's second search shows that its first did not, and what a
second search that held back the first one's sentences would have shown, on
one main-agent run, with no model (docs/plan.md, Stage 6b, From the traces).

    python -m src.eval.agent_second \
        --config configs/orchestrator_guard_wide_unsup_keepans_thin_replan_compare.yaml \
        --run orchestrator_guard_wide_unsup_keepans_thin_replan_compare_hotpot_explore \
        --control orchestrator_guard_wide_unsup_keepans_thin_hotpot_explore \
        --out agent_second_dev6_hotpot_explore

A subagent searches up to twice over the question's own pool, top_k each
time. The second search ranks the pool afresh: what it returns can repeat the
first search, and the keep step is shown all of it but what the lookup has
kept. This counts, per lookup that searched twice (R1, R2 the two retrieved
lists, from the trace's hops):

  repeat       |R2 & R1|, sentences the second search returns again
  new          |R2 - R1|
  reshown      sentences of R2 & R1 shown again to the keep step (not kept at
               the first), and kept_again how many of them it kept the second
               time: what a second search that held R1 back would lose
  gold_new     gold sentences (the question's supporting sentences) first
               shown to this lookup by its second search
  held_lookup  the same for a second search that held back R1: the second
               query asked for top_k + |R1| under the same retriever, R1 taken
               out, the first top_k of the rest
  held_lost    sentences of R2 - R1 that the held-back search does not return
               (the hybrid's min-max fusion is over a width tied to the k
               asked, so a wider ask can reorder the tail)
  held_seen    held_lookup's count, holding back every sentence any earlier
               search of the question retrieved (the agent's seen ids)

The held-back searches are retrieval only: the pool is indexed again with the
run's retriever and the second query asked again. A question counts as
reproduced when asking for top_k gives back every retrieved list of the run
exactly; where it does not (equal scores ordered otherwise on this machine,
mostly near-duplicate sentences) its held-back counts are left out of the
tables, which say over how many they are summed. Nothing downstream is
simulated: the keep step, the lookup's answer and every later lookup would
read something else, so a held-back count says which sentences would have
been put in front of the keep step, not what it would have kept.

Writes:

  results/<out>_rows.csv       one row per lookup that searched twice: outcome
                               of its question, plan shape, the counts above
                               (no gold text)
  results/<out>_second.csv     for the run (and the control) apart, by outcome
                               and all: lookups, share that searched twice,
                               and the counts above summed
  results/<out>_questions.csv  by outcome: questions, and how many had the
                               answer sentence (the gold string, agent_losses'
                               test) or every gold sentence among everything
                               retrieved, as run and with every second search
                               held back (held_lookup; later lookups' queries
                               as they were), and on how many a sentence
                               holding the answer string was passed over at a
                               lookup's first search and kept when its second
                               search showed it again (answer_kept_again, over
                               all questions)

Gold (supporting ids and answer strings) is read only to count and place.
"""
import argparse
import sys
from pathlib import Path

from src.eval.agent_losses import PLACES, holds, load_gold, load_run, place_of, write
from src.eval.agent_traces import plan_shape, plan_step

OUTCOMES = ("right",) + PLACES
COUNTS = ("repeat", "new", "reshown", "kept_again", "gold_new", "held_lookup", "held_lost", "held_seen")


def lookup_searches(trace):
    """[(sub, [(hop, query, shown ids, kept ids)])] in order, one per lookup,
    from the subagent keep steps."""
    out, by = [], {}
    for st in trace.get("steps", []):
        if st.get("role") != "subagent" or "sub_answer" in st or "query" not in st:
            continue
        sub = st.get("sub")
        if sub not in by:
            by[sub] = []
            out.append((sub, by[sub]))
        by[sub].append((int(st["hop"]), st["query"], list(st.get("shown", [])),
                        list(st.get("kept", []))))
    return out


def held_back(rank, query, hold, k):
    """The first k of rank(query, k + |hold|) (chunk ids, best first) that are
    not held."""
    hold = set(hold)
    return [c for c in rank(query, k + len(hold)) if c not in hold][:k]


def lookup_rows(trace, gold_ids, rank, k):
    """One dict per lookup that searched twice. rank(query, n) -> the first n
    of the pool's chunk ids, best first, under the run's retriever; gold_ids
    the supporting sentences."""
    hops = trace["hops"]
    gold_ids = set(gold_ids)
    out, seen = [], set()
    for sub, searches in lookup_searches(trace):
        before = set(seen)
        for hop, _, _, _ in searches:
            seen |= set(hops[hop]["retrieved"])
        if len(searches) < 2:
            continue
        (h1, _, _, kept1), (h2, q2, shown2, kept2) = searches[:2]
        r1, r2 = hops[h1]["retrieved"], hops[h2]["retrieved"]
        s1, s2 = set(r1), set(r2)
        reshown = [c for c in shown2 if c in s1]
        lk = set(held_back(rank, q2, r1, k))
        sn = set(held_back(rank, q2, before | s1, k))
        out.append({"sub": sub, "repeat": len(s2 & s1), "new": len(s2 - s1),
                    "reshown": len(reshown), "kept_again": sum(c in kept2 for c in reshown),
                    "kept_again_gold": sum(c in kept2 and c in gold_ids for c in reshown),
                    "gold_new": len((s2 - s1) & gold_ids),
                    "held_lookup": len((lk - s1) & gold_ids),
                    "held_lost": len((s2 - s1) - lk),
                    "held_seen": len((sn - s1) & gold_ids),
                    "_held": lk, "_r2": s2, "_again": {c for c in reshown if c in kept2}})
    return out


def question_sets(trace, lrows):
    """(everything retrieved, everything retrieved with each second search
    swapped for its held_lookup search)."""
    got = {c for h in trace["hops"] for c in h["retrieved"]}
    # the second searches' sentences go where no other search retrieved them,
    # then the held-back searches' come in
    hop2 = {searches[1][0] for _, searches in lookup_searches(trace) if len(searches) > 1}
    others = {c for j, h in enumerate(trace["hops"]) if j not in hop2 for c in h["retrieved"]}
    second = {c for r in lrows for c in r["_r2"]}
    swapped = (got - (second - others)) | {c for r in lrows for c in r["_held"]}
    return got, swapped


def outcome_of(qa_row, trace, golds, texts):
    return "right" if float(qa_row["em"]) else place_of(trace, golds, texts)


def run_rows(rows, traces, gold, gold_ids, rank, k, bad=()):
    """([lookup rows], [question rows]) for one run; bad: ids whose retrieved
    lists rank does not give back (reproduced = 0)."""
    lrows, qrows = [], []
    for i, r in rows.items():
        t = traces[i]
        golds, texts = gold[i]
        out = outcome_of(r, t, golds, texts)
        shape = plan_shape(plan_step(t)["plan"])
        rank_i = (lambda q, n, i=i: rank(i, q, n))
        lr = lookup_rows(t, gold_ids[i], rank_i, k)
        n_lookups = len(lookup_searches(t))
        got, swapped = question_sets(t, lr)

        def answer_in(ids):
            return int(any(holds(texts[c], g) for c in ids if c in texts for g in golds))
        gi = set(gold_ids[i])
        qrows.append({"id": i, "qtype": r["qtype"], "outcome": out, "reproduced": int(i not in bad),
                      "lookups": n_lookups,
                      "twice": len(lr), "answer_got": answer_in(got),
                      "answer_held": answer_in(swapped),
                      "answer_kept_again": answer_in({c for x in lr for c in x["_again"]}),
                      "complete_got": int(gi <= got), "complete_held": int(gi <= swapped)})
        for x in lr:
            lrows.append({"id": i, "qtype": r["qtype"], "shape": shape, "outcome": out,
                          "reproduced": int(i not in bad),
                          **{c: v for c, v in x.items() if not c.startswith("_")}})
    return lrows, qrows


def second_table(named):
    """named: [(run name, lookup rows, question rows)] -> rows by outcome."""
    out = []
    for name, lrows, qrows in named:
        for o in OUTCOMES + ("all",):
            ls = [r for r in lrows if o in ("all", r["outcome"])]
            qs = [r for r in qrows if o in ("all", r["outcome"])]
            if not qs:
                continue
            n_lookups = sum(q["lookups"] for q in qs)
            row = {"run": name, "outcome": o, "questions": len(qs), "lookups": n_lookups,
                   "twice": len(ls), "twice_share": round(len(ls) / n_lookups, 4) if n_lookups else ""}
            rep = [r for r in ls if r["reproduced"]]
            row["held_over"] = len(rep)
            for c in COUNTS + ("kept_again_gold",):
                row[c] = sum(r[c] for r in (rep if c.startswith("held") else ls))
            row["gold_new_over_held"] = sum(r["gold_new"] for r in rep)
            row["repeat_mean"] = round(row["repeat"] / len(ls), 4) if ls else ""
            out.append(row)
    return out


def questions_table(named):
    out = []
    for name, _, qrows in named:
        for o in OUTCOMES + ("all",):
            qs = [r for r in qrows if o in ("all", r["outcome"])]
            if not qs:
                continue
            rep = [r for r in qs if r["reproduced"]]
            row = {"run": name, "outcome": o, "questions": len(qs), "reproduced": len(rep)}
            for c in ("answer_got", "answer_held", "complete_got", "complete_held"):
                row[c] = sum(r[c] for r in rep)
            row["answer_kept_again"] = sum(r["answer_kept_again"] for r in qs)
            row["answer_gained"] = sum(r["answer_held"] and not r["answer_got"] for r in rep)
            row["answer_lost"] = sum(r["answer_got"] and not r["answer_held"] for r in rep)
            row["complete_gained"] = sum(r["complete_held"] and not r["complete_got"] for r in rep)
            row["complete_lost"] = sum(r["complete_got"] and not r["complete_held"] for r in rep)
            out.append(row)
    return out


def pool_ranker(cfg, examples):
    """rank(id, query, n) -> the first n of the question's pool, best first,
    under the run's retriever; the pool is indexed once per question, when
    first asked."""
    from src.retrieval.base import get_retriever
    from src.retrieval.corpus import index_texts
    retr = get_retriever(cfg)
    titles = getattr(cfg.retrieval, "index_titles", False)
    state = {"id": None}

    def rank(i, query, n):
        ex = examples[i]
        if state["id"] != i:
            if titles:
                retr.index(ex.chunks, index_texts(ex.chunks, True))
            else:
                retr.index(ex.chunks)
            state["id"] = i
        return [h.chunk.chunk_id for h in retr.retrieve(query, n)]
    return rank


def not_reproduced(rank, traces, k):
    """{id: how many of its retrieved lists rank(id, query, k) does not give
    back}, for the questions with any."""
    bad = {}
    for i, t in traces.items():
        n = sum(rank(i, h["query"], k) != h["retrieved"] for h in t["hops"])
        if n:
            bad[i] = n
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="the run's config (its retriever and top_k)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--control")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/processed/hotpotqa_dev.jsonl")
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    from src.config import load_config
    from src.eval.run_qa import load_examples
    cfg = load_config(args.config)
    assert getattr(cfg.retrieval, "corpus", None) in (None, ""), "pool runs only"
    k = cfg.retrieval.top_k
    rows, traces = load_run(args.results, args.run)
    named_runs = [("run", rows, traces)]
    if args.control:
        base_rows, base_traces = load_run(args.results, args.control)
        assert set(rows) == set(base_rows), "the two runs must hold the same questions"
        named_runs.append(("control", base_rows, base_traces))
    examples = {e.id: e for e in load_examples(args.data, ids=list(rows))}
    gold = load_gold(args.data, rows)
    gold_ids = {i: list(e.gold_chunk_ids) for i, e in examples.items()}
    rank = pool_ranker(cfg, examples)
    named = []
    for name, rs, ts in named_runs:
        bad = not_reproduced(rank, ts, k)
        lr, qr = run_rows(rs, ts, gold, gold_ids, rank, k, bad)
        named.append((name, lr, qr))
        n_lists = sum(len(t["hops"]) for t in ts.values())
        print(f"{name}: {sum(bad.values())} of {n_lists} retrieved lists not reproduced, in "
              f"{len(bad)} questions; {len(lr)} lookups searched twice", file=sys.stderr)
    out = Path(args.results) / args.out
    write(f"{out}_rows.csv", named[0][1])
    second = second_table(named)
    questions = questions_table(named)
    write(f"{out}_second.csv", second)
    write(f"{out}_questions.csv", questions)
    for r in second + questions:
        print(r)


if __name__ == "__main__":
    main()
