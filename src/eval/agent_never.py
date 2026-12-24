"""What the later searches of each lookup asked, and the never retrieved of one
main-agent run question by question, read with no model (docs/plan.md, Stage
6b, From the traces).

    python -m src.eval.agent_never \
        --run orchestrator_guard_wide_unsup_keepans_thin_replan_compare_hotpot_explore \
        --control orchestrator_guard_wide_unsup_keepans_thin_hotpot_explore \
        --out agent_never_dev6_hotpot_explore

agent_misses places the never retrieved (MISS) and says where the answer
paragraph was first named; this reads the searches. A subagent searches up to
twice: the first search is the lookup as asked (#k filled in), a later one is
the query its keep step wrote after reading what the first one showed. Writes:

  results/<out>_second.csv  every lookup by the outcome of its question (right,
                            or the place of the wrong answer, agent_losses
                            PLACES): how many made a later search and what the
                            first later one asked (SECOND), and whether it named
                            a pool paragraph the lookup as asked does not name
                            (new_title, gold-free)
  results/<out>_never.csv   the rows below counted by MISS kind: plan shape,
                            NAMED, how many a lookup touched and what its later
                            search asked, and whether a sentence next to the
                            answer sentence was retrieved
                            (agent_misses.answer_sentence)
  results/<out>_rows.csv    one row per never-retrieved question: plan shape,
                            the planner's follow-up (agent_drops.REPLAN), MISS,
                            where the answer paragraph was named, the first
                            lookup that retrieved a sentence of it (TOUCHED by)
                            with what its later search asked and whether that
                            named the answer paragraph, and the lookups as
                            asked with their later queries and answers (no gold
                            text)
  results/<out>_moves.csv   (--control) each question's outcome in the control
                            against the run, counted where either is never
                            retrieved, with how many are one-lookup plans, how
                            many the follow-up added to, and how many give the
                            same reply

SECOND, for a lookup's first later search, the first that holds:

  none       the lookup answered after one search
  restates   the query's content words are all in the lookup as asked: the same
             lookup in other words
  question   its new words are all in the question: a part of the question the
             lookup left out
  shown      its new words are all in sentences an earlier search of the same
             lookup showed: something read and followed
  own        some new word is in none of them

Content words are agent_misses.content_words (normalized, without stopwords
and question words). A word test: "shown" says the words were there, not that
the query was written from them, and a query that adds a word of its own to a
followed name counts as "own". new_title is agent_misses.names over the
question's pool titles, which are not gold; whether the later search named the
answer paragraph reads a gold-derived title, only to place.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

from src.eval.agent_drops import OUTCOMES, outcome, replan_kind
from src.eval.agent_losses import PLACES, load_gold, load_run, place_of, write
from src.eval.agent_misses import NAMED, answer_sentence, content_words, miss_kind, names, where_named
from src.eval.agent_traces import load_titles, lookups, plan_shape, plan_step, title_of
from src.eval.answer_metrics import normalize

SECOND = ("none", "restates", "question", "shown", "own")


def searches(trace):
    """[(sub, lookup as asked, [(query, shown ids)] in order)], one per lookup
    that searched, from the subagent's keep steps."""
    out, by = [], {}
    for st in trace.get("steps", []):
        if st.get("role") != "subagent" or "sub_answer" in st or "query" not in st:
            continue
        sub = st.get("sub")
        if sub not in by:
            by[sub] = (sub, st.get("sub_question", st["query"]), [])
            out.append(by[sub])
        by[sub][2].append((st["query"], list(st.get("shown", []))))
    return out


_POSS = re.compile(r"['\u2019]s\b")


def words(text):
    """content_words after dropping a possessive 's (so "Egeberg's" is Egeberg)."""
    return content_words(_POSS.sub("", text))


def new_names(lookup, query):
    """The capitalized or numeric words of the query (a name, a year) that the
    lookup as asked does not hold, normalized."""
    raw = re.findall(r"[^\W_][\w.'\u2019&-]*", _POSS.sub("", query))
    caps = set()
    for w in raw:
        if w[0].isupper() or w[0].isdigit():
            caps |= words(w)
    return caps - words(lookup)


def second_kind(lookup, question, queries, texts):
    """One of SECOND for a lookup's searches ([(query, shown ids)])."""
    if len(queries) < 2:
        return "none"
    new = new_names(lookup, queries[1][0])
    if not new:
        return "restates"
    if new <= words(question):
        return "question"
    seen = set()
    for _, shown in queries[:1]:
        for c in shown:
            seen |= words(texts.get(c, ""))
    return "shown" if new <= seen else "own"


def new_title(lookup, query, pool_titles):
    """The later query names a pool paragraph that the lookup does not."""
    return any(names(query, t) and not names(lookup, t) for t in pool_titles)


def touched_by(trace, para):
    """The first lookup (0-based sub) whose searches retrieved a sentence of the
    paragraph, or None."""
    for sub, _, qs in searches(trace):
        if any(title_of(c) == para for _, shown in qs for c in shown):
            return sub
    return None


def second_table(rows, traces, gold):
    """Every lookup that searched, by its question's outcome."""
    per = []
    for i in rows:
        t, texts = traces[i], gold[i][1]
        o = outcome(rows[i], t, gold[i])
        q = plan_step(t).get("question", "")
        pool = {title_of(c) for c in texts}
        for _, lk, qs in searches(t):
            later = qs[1][0] if len(qs) > 1 else ""
            per.append((o, second_kind(lk, q, qs, texts), bool(later) and new_title(lk, later, pool)))
    out = []
    for o in OUTCOMES + ("all",):
        rs = [r for r in per if o == "all" or r[0] == o]
        if not rs:
            continue
        row = {"outcome": o, "lookups": len(rs), "later_search": sum(r[1] != "none" for r in rs)}
        for k in SECOND:
            row[k] = sum(r[1] == k for r in rs)
        row["new_title"] = sum(r[2] for r in rs)
        out.append(row)
    return out


def never_rows(rows, traces, gold, titles):
    """One row per wrong answer that agent_losses places in not_retrieved."""
    out = []
    for i in rows:
        t, (golds, texts) = traces[i], gold[i]
        if float(rows[i]["em"]) or place_of(t, golds, texts) != "not_retrieved":
            continue
        q = plan_step(t).get("question", "")
        kind, para = miss_kind(t, golds, texts, titles[i])
        ss = {sub: (lk, qs) for sub, lk, qs in searches(t)}
        k = touched_by(t, para) if para else None
        row = {"id": i, "qtype": rows[i]["qtype"], "shape": plan_shape(plan_step(t)["plan"]),
               "replan": replan_kind(t), "lookups": len(lookups(t)), "miss": kind,
               "named": where_named(t, para, q) if para else "",
               "touched_by": "" if k is None else k + 1,
               "touched_second": "", "touched_second_names": "", "neighbour_retrieved": ""}
        if kind == "para_partly":
            row["neighbour_retrieved"] = int(answer_sentence(t, golds, texts, para)[1])
        if k is not None and k in ss:
            lk, qs = ss[k]
            row["touched_second"] = second_kind(lk, q, qs, texts)
            row["touched_second_names"] = int(len(qs) > 1 and names(qs[1][0], para))
        row["seconds"] = " | ".join(second_kind(lk, q, qs, texts) for lk, qs in ss.values())
        row["any_second_names"] = int(bool(para) and any(len(qs) > 1 and names(qs[1][0], para)
                                                         for _, qs in ss.values()))
        row["lookups_asked"] = " | ".join(
            f"{s['sub_question']} -> {ss[s['sub']][1][1][0] if s.get('sub') in ss and len(ss[s['sub']][1]) > 1 else '-'}"
            f" = {s['sub_answer']}" for s in lookups(t))
        row["reply"] = rows[i].get("answer_pred", "")
        out.append(row)
    return out


def summary(per):
    """The never-retrieved rows counted by MISS kind and by TOUCHED."""
    out = []
    for kind in ("title", "not_in_pool", "para_partly", "para_unseen", "all"):
        rs = [r for r in per if kind == "all" or r["miss"] == kind]
        if not rs:
            continue
        row = {"miss": kind, "n": len(rs)}
        for s in ("one", "parallel", "chain"):
            row[f"plan_{s}"] = sum(r["shape"] == s for r in rs)
        for w in NAMED:
            row[f"named_{w}"] = sum(r["named"] == w for r in rs)
        row["touched"] = sum(r["touched_by"] != "" for r in rs)
        for k in SECOND:
            row[f"touched_{k}"] = sum(r["touched_second"] == k for r in rs)
        row["touched_second_names"] = sum(r["touched_second_names"] == 1 for r in rs)
        row["any_second_names"] = sum(r["any_second_names"] for r in rs)
        row["neighbour_retrieved"] = sum(r["neighbour_retrieved"] == 1 for r in rs)
        row["replan_added"] = sum(r["replan"] == "added" for r in rs)
        out.append(row)
    return out


def moves_table(rows, traces, base_rows, base_traces, gold):
    """Control outcome against run outcome, where either is never retrieved."""
    cells = {}
    for i in rows:
        a = outcome(base_rows[i], base_traces[i], gold[i])
        b = outcome(rows[i], traces[i], gold[i])
        if "not_retrieved" not in (a, b):
            continue
        c = cells.setdefault((a, b), {"control": a, "run": b, "n": 0, "one_lookup_plan": 0, "added": 0,
                                      "same_answer": 0})
        c["n"] += 1
        c["one_lookup_plan"] += len(plan_step(traces[i])["plan"]) <= 1
        c["added"] += replan_kind(traces[i]) == "added"
        c["same_answer"] += normalize(rows[i]["answer_pred"]) == normalize(base_rows[i]["answer_pred"])
    order = {o: k for k, o in enumerate(OUTCOMES)}
    return sorted(cells.values(), key=lambda r: (order[r["control"]], order[r["run"]]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", nargs="+", default=["data/processed/hotpotqa_dev.jsonl"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--control", help="the same questions without the planner's follow-up")
    args = ap.parse_args(argv)
    rows, traces = load_run(args.results, args.run)
    gold = load_gold(args.data, rows)
    titles = load_titles(args.data, rows)
    out = Path(args.results) / args.out
    per = never_rows(rows, traces, gold, titles)
    named = [("second", second_table(rows, traces, gold)), ("never", summary(per)), ("rows", per)]
    if args.control:
        base_rows, base_traces = load_run(args.results, args.control)
        assert set(base_rows) == set(rows), "the control must have the same questions"
        named.append(("moves", moves_table(rows, traces, base_rows, base_traces, gold)))
    for name, t in named:
        write(f"{out}_{name}.csv", t)
        if name == "rows":
            continue
        print(f"== {name}")
        w = csv.DictWriter(sys.stdout, fieldnames=list(t[0]))
        w.writeheader()
        w.writerows(t)


if __name__ == "__main__":
    main()
