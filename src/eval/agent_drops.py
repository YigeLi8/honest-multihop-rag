"""The answers that were retrieved and not kept, read from one main-agent run
with no model: what the subagent shown the answer sentence was asking, and
what it kept and answered instead (docs/plan.md, Stage 6b, From the traces).

    python -m src.eval.agent_drops \
        --run orchestrator_guard_wide_unsup_keepans_thin_hotpot_explore \
        --out agent_drops_hotpot_explore

agent_traces already says which subagent was shown the sentence and what
broke the chain first; this reads the step that decided it. For every wrong
answer that agent_losses.place_of puts in dropped, the deciding lookup is the
last lookup whose keep steps were shown a retrieved sentence holding the gold
string (a holder). Writes:

  results/<out>_rows.csv    one row per dropped question: the first break
                            (agent_traces.CHAIN), ASKED, KEPT and FROM for its
                            deciding lookup, the holder's place, and the
                            lookup and its answer (no gold text)
  results/<out>_asked.csv   the same counted by ASKED, bridge and comparison
                            apart
  results/<out>_dangling.csv  plans with a dangling lookup (below), over every
                            question

ASKED, what the deciding lookup asked about, the first that holds:

  title_answer   a holder's paragraph has the gold answer for its title
                 ("Mr. Church::0"), so no lookup could name it before it was
                 answered; read with the hand counts, not with the others
  answer_para    it names the paragraph of a holder it was shown (every word
                 of the title, without a parenthesis, in the lookup as asked,
                 #k filled in): it asked about the entity whose sentence
                 answers, and kept or answered otherwise
  question_only  it names no holder's paragraph, and the holder's paragraph is
                 named in the question: a lookup about another part of the
                 question was shown it in passing
  other          neither: the lookup asked about something else (on a chain,
                 often an earlier lookup's wrong answer pasted in)

KEPT, what its keep steps kept: holder_para (a sentence of a holder's
paragraph, not the holder), other (only other paragraphs), nothing. A holder
itself cannot be kept, or the question would not be dropped.

A planned lookup is dangling (dangling, gold-free) when it is not the first,
has no #k, and points back in words: "this", "these" or "those", "that"
followed by a noun of a short list ("that building"), or a subject or object
pronoun ("he", "they"; not "his" or "her", which mostly refer within the
lookup, "his B.A."). Such a lookup is asked as written, without the answer
it points to. results/<out>_dangling.csv counts plans with one over every
question, by plan shape, with EM and the wrong answers by place. The word
list catches "this island" and misses "the island"; a pronoun can refer to
an entity named in the same lookup ("Where was Ann born and where did she
die?"), so it overcounts as well.

FROM, where its answer string is: added (the sentence B8 added for it,
pipeline.keep_answer_sentence), kept (a sentence it kept), shown (a sentence
its searches retrieved and it did not keep), nowhere (in none of them, or yes,
no or empty).

With --control RUN (the same questions run without pipeline.replan, B10),
two tables more, read beside the ones above and not changing them:

  results/<out>_replan.csv  every question and the dropped ones by plan shape
                            and what the planner's follow-up did (REPLAN):
                            EM, wrong by place, and for the dropped whether the
                            deciding lookup was one it added and whether an
                            added lookup only repeats an earlier answer
  results/<out>_moves.csv   each question's outcome in the control against the
                            run (right, or the place of the wrong answer),
                            counted where either is dropped, with how many of
                            them the follow-up touched

REPLAN: planned (two lookups or more planned, never asked), off (one lookup
and no follow-up step, a run without B10), done (DONE at once), refused (a
reply that named no new lookup: one already asked, or unreadable), added (at
least one lookup added). An added lookup is an echo when it has no question
word and holds an earlier lookup's answer or is held by it ("David Spade"),
a word test: it says the planner pasted a found name back, not what it meant.

"names" is a word test and the title is gold-derived for the gold paragraphs
(read here only to place): a lookup that names the entity by another form
("JFK") counts as not naming it, and a lookup whose words happen to cover a
short title counts as naming it. Read by hand in docs/plan.md.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

from src.eval.agent_losses import PLACES, holds, load_gold, load_run, place_of, write
from src.eval.agent_misses import names
from src.eval.agent_traces import (_REF, _WH, first_break, holders, load_titles, lookups, plan_shape,
                                   plan_step, title_of)
from src.eval.answer_metrics import normalize

ASKED = ("title_answer", "answer_para", "question_only", "other")
KEPT = ("holder_para", "other", "nothing")
REPLAN = ("planned", "off", "done", "refused", "added")
OUTCOMES = ("right",) + PLACES
FROM = ("added", "kept", "shown", "nowhere")

_BACK = re.compile(
    r"\b(this|these|those)\b"
    r"|\bthat (person|man|woman|building|island|city|town|film|movie|band|company|team|"
    r"country|state|place|player|actor|actress|show|series|album|song|book|group|"
    r"organization|university|school|river|area|event|game|one|character|author|singer)\b"
    r"|\b(he|she|him|they|them)\b", re.I)


def dangling(plan):
    """Indices (0-based) of planned lookups after the first that have no #k
    and point back in words."""
    return [k for k, p in enumerate(plan) if k and not _REF.search(p) and _BACK.search(p)]


def keep_steps(trace, k):
    """The keep steps (one per search) of lookup k, in order."""
    return [s for s in trace.get("steps", [])
            if s.get("role") == "subagent" and "shown" in s and s.get("sub") == k]


def deciding(trace, hold):
    """(index of the last lookup whose keep steps were shown a holder, the
    holders it was shown) or (None, set())."""
    for k in range(len(lookups(trace)) - 1, -1, -1):
        seen = {c for s in keep_steps(trace, k) for c in s["shown"]} & hold
        if seen:
            return k, seen
    return None, set()


def asked(lookup, question, seen, golds=()):
    """One of ASKED for a lookup shown the holders seen."""
    paras = {title_of(c) for c in seen}
    if any(names(g, t) and names(t, g) for t in paras for g in golds):
        return "title_answer"
    if any(names(lookup, t) for t in paras):
        return "answer_para"
    if any(names(question, t) for t in paras):
        return "question_only"
    return "other"


def kept_kind(trace, k, seen):
    """One of KEPT for lookup k."""
    kept = {c for s in keep_steps(trace, k) for c in s.get("kept", [])}
    if not kept:
        return "nothing"
    paras = {title_of(c) for c in seen}
    return "holder_para" if any(title_of(c) in paras for c in kept) else "other"


def answer_from(trace, k, texts):
    """One of FROM for lookup k's answer."""
    sub = lookups(trace)[k]
    a = sub.get("sub_answer", "")
    if normalize(a) in ("", "yes", "no"):
        return "nowhere"
    steps = keep_steps(trace, k)
    kept = [c for s in steps for c in s.get("kept", [])]
    shown = [c for s in steps for c in s["shown"]]

    def among(ids):
        return any(holds(texts.get(c, ""), a) for c in ids)
    if among(sub.get("added", [])):
        return "added"
    if among(kept):
        return "kept"
    return "shown" if among(shown) else "nowhere"


def holder_place(trace, k, seen, gold_titles):
    """(a holder shown to lookup k is in a gold paragraph, the first such
    holder opens its paragraph, its best position in a list lookup k was
    shown, from 1)."""
    gold = sorted(c for c in seen if title_of(c) in gold_titles)
    first = (gold or sorted(seen))[0]
    pos = min(s["shown"].index(c) + 1 for s in keep_steps(trace, k) for c in seen if c in s["shown"])
    return bool(gold), first.rsplit("::", 1)[1] == "0", pos


def follow_ups(trace):
    return [s for s in trace.get("steps", []) if s.get("role") == "replanner"]


def replan_kind(trace):
    """One of REPLAN for a question's plan and the planner's follow-up."""
    plan, subs, asks = plan_step(trace)["plan"], lookups(trace), follow_ups(trace)
    if len(plan) >= 2:
        return "planned"
    if len(subs) > max(len(plan), 1):
        return "added"
    if not asks:
        return "off"
    return "done" if normalize(asks[0].get("reply", "")).startswith("done") else "refused"


def added_lookups(trace):
    """[(index, lookup as asked, earlier answers)] for the lookups the
    follow-up added, after the planned ones."""
    plan, subs = plan_step(trace)["plan"], lookups(trace)
    n = max(len(plan), 1)
    return [(k, subs[k]["sub_question"], [s["sub_answer"] for s in subs[:k]]) for k in range(n, len(subs))]


def is_echo(lookup, answers):
    """An added lookup that only repeats an earlier answer: no question word,
    and it holds that answer or is held by it."""
    if _WH.search(lookup):
        return False
    return any(normalize(a) and (holds(lookup, a) or holds(a, lookup)) for a in answers)


def outcome(row, trace, gold):
    """right, or the place of the wrong answer (one of OUTCOMES)."""
    return "right" if float(row["em"]) else place_of(trace, *gold)


def replan_table(rows, traces, gold):
    """Every question and the dropped ones by plan shape and REPLAN."""
    out = []
    keys = [(plan_shape(plan_step(traces[i])["plan"]), replan_kind(traces[i])) for i in rows]
    groups = sorted(set(keys)) + [("all", "all")]
    for shape, kind in groups:
        qs = [i for i, k in zip(rows, keys) if (shape, kind) == ("all", "all") or k == (shape, kind)]
        place = {i: outcome(rows[i], traces[i], gold[i]) for i in qs}
        drop = [i for i in qs if place[i] == "dropped"]
        k_dec = [deciding(traces[i], holders(traces[i], *gold[i]))[0] for i in drop]
        n_plan = [max(len(plan_step(traces[i])["plan"]), 1) for i in drop]
        row = {"shape": shape, "replan": kind, "n": len(qs),
               "em": round(sum(p == "right" for p in place.values()) / len(qs), 4)}
        for p in PLACES:
            row[f"wrong_{p}"] = sum(v == p for v in place.values())
        row["added_lookups"] = sum(len(added_lookups(traces[i])) for i in qs)
        row["added_echo"] = sum(is_echo(a, ans) for i in qs for _, a, ans in added_lookups(traces[i]))
        row["dropped_deciding_added"] = sum(k is not None and k >= n for k, n in zip(k_dec, n_plan))
        row["dropped_with_echo"] = sum(any(is_echo(a, ans) for _, a, ans in added_lookups(traces[i]))
                                       for i in drop)
        out.append(row)
    return out


def moves_table(rows, traces, base_rows, base_traces, gold):
    """Control outcome against run outcome, where either is dropped."""
    cells = {}
    for i in rows:
        a = outcome(base_rows[i], base_traces[i], gold[i])
        b = outcome(rows[i], traces[i], gold[i])
        if "dropped" not in (a, b):
            continue
        c = cells.setdefault((a, b), {"control": a, "run": b, "n": 0, "one_lookup_plan": 0, "added": 0,
                                      "same_answer": 0})
        c["n"] += 1
        c["one_lookup_plan"] += len(plan_step(traces[i])["plan"]) <= 1
        c["added"] += replan_kind(traces[i]) == "added"
        c["same_answer"] += normalize(rows[i]["answer_pred"]) == normalize(base_rows[i]["answer_pred"])
    order = {o: k for k, o in enumerate(OUTCOMES)}
    return sorted(cells.values(), key=lambda r: (order[r["control"]], order[r["run"]]))


def tables(rows, traces, gold, titles):
    ids = list(rows)
    dropped = [i for i in ids if not float(rows[i]["em"])
               and place_of(traces[i], *gold[i]) == "dropped"]
    per = []
    for i in dropped:
        t, (golds, texts) = traces[i], gold[i]
        question = plan_step(t).get("question", "")
        subs = lookups(t)
        k, seen = deciding(t, holders(t, golds, texts))
        row = {"id": i, "qtype": rows[i]["qtype"], "shape": plan_shape(plan_step(t)["plan"]),
               "break": first_break(t, rows[i]["qtype"], titles[i], question)[0],
               "lookups": len(subs), "dangling": int(bool(dangling(plan_step(t)["plan"]))),
               "deciding": "" if k is None else k + 1}
        if k is None:
            row.update(asked="", kept="", answer_from="", is_last="", holder_gold="",
                       holder_first="", holder_pos="", lookup="", lookup_answer="")
        else:
            g, first, pos = holder_place(t, k, seen, titles[i])
            row.update(asked=asked(subs[k]["sub_question"], question, seen, golds),
                       kept=kept_kind(t, k, seen), answer_from=answer_from(t, k, texts),
                       is_last=int(k == len(subs) - 1), holder_gold=int(g),
                       holder_first=int(first), holder_pos=pos,
                       lookup=subs[k]["sub_question"], lookup_answer=subs[k]["sub_answer"])
        row["reply"] = rows[i].get("answer_pred", "")
        per.append(row)

    tab = []
    for qt in ("bridge", "comparison", "all"):
        qrows = [r for r in per if qt == "all" or r["qtype"] == qt]
        for a in ASKED + ("all",):
            rs = [r for r in qrows if a == "all" or r["asked"] == a]
            if not rs and a != "all":
                continue
            row = {"qtype": qt, "asked": a, "n": len(rs), "is_last": sum(r["is_last"] == 1 for r in rs)}
            for kk in KEPT:
                row[f"kept_{kk}"] = sum(r["kept"] == kk for r in rs)
            for f in FROM:
                row[f"from_{f}"] = sum(r["answer_from"] == f for r in rs)
            row["dangling"] = sum(r["dangling"] == 1 for r in rs)
            row["holder_gold"] = sum(r["holder_gold"] == 1 for r in rs)
            row["holder_first"] = sum(r["holder_first"] == 1 for r in rs)
            row["holder_pos_1"] = sum(r["holder_pos"] == 1 for r in rs)
            for b in ("off_path", "no_chain", "intact"):
                row[f"break_{b}"] = sum(r["break"] == b for r in rs)
            row["break_else"] = len(rs) - sum(row[f"break_{b}"] for b in ("off_path", "no_chain", "intact"))
            tab.append(row)

    place = {i: place_of(traces[i], *gold[i]) for i in ids}
    dtab = []
    for shape in ("parallel", "chain", "all"):
        for dg in (True, False):
            qs = [i for i in ids if (shape == "all" or plan_shape(plan_step(traces[i])["plan"]) == shape)
                  and bool(dangling(plan_step(traces[i])["plan"])) == dg]
            if not qs:
                continue
            row = {"shape": shape, "dangling": int(dg), "n": len(qs),
                   "bridge": sum(rows[i]["qtype"] == "bridge" for i in qs),
                   "em": round(sum(float(rows[i]["em"]) for i in qs) / len(qs), 4),
                   "wrong": sum(not float(rows[i]["em"]) for i in qs)}
            for p in PLACES:
                row[f"wrong_{p}"] = sum(not float(rows[i]["em"]) and place[i] == p for i in qs)
            dtab.append(row)
    return per, tab, dtab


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
    named = list(zip(("rows", "asked", "dangling"), tables(rows, traces, gold, titles)))
    if args.control:
        base_rows, base_traces = load_run(args.results, args.control)
        assert set(base_rows) == set(rows), "the control must have the same questions"
        named += [("replan", replan_table(rows, traces, gold)),
                  ("moves", moves_table(rows, traces, base_rows, base_traces, gold))]
    for name, t in named:
        write(f"{out}_{name}.csv", t)
        print(f"== {name}")
        w = csv.DictWriter(sys.stdout, fieldnames=list(t[0]))
        w.writeheader()
        w.writerows(t)


if __name__ == "__main__":
    main()
