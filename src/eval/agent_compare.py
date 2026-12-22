"""The read with the string there on the agent with B10 and B11, and what a
compare read wrote where its answer is wrong, without a model (docs/plan.md,
Stage 6b, From the traces, 22 Dec).

    python -m src.eval.agent_compare \
        --run orchestrator_guard_wide_unsup_keepans_thin_replan_compare_hotpot_explore \
        --control orchestrator_guard_wide_unsup_keepans_thin_hotpot_explore \
        --compare-runs orchestrator_guard_wide_unsup_keepans_thin_replan_compare_hotpot_explore \
            hybrid_ircot_guard_titles_unsup_compare_hotpot_explore \
            orchestrator_guard_wide_unsup_keepans_thin_replan_compare_2wiki_explore \
            hybrid_ircot_guard_titles_unsup_compare_2wiki_explore \
        --out agent_compare_explore

Writes:

  results/<out>_reads.csv    the run's wrong answers with the gold string in
                             what was read (agent_losses.place_of ==
                             in_context), by the read that gave the answer
                             (SOURCES) and by agent_reads' class of the reply,
                             with how many a B10 lookup was added to, how many
                             had the last lookup's answer equal to the gold,
                             and how many were wrong in the same place in the
                             control (the frozen agent, the same ids)
  results/<out>_compare.csv  for each run of --compare-runs, its questions
                             whose compare read stood ("+compare" in
                             stop_reason): n, right, and the wrong ones by
                             what the compare reply wrote (COMPARE_KINDS)

The read that gave the answer (SOURCES), the first that holds: compare (the
compare read stood), guard (the guard gave the final read a second read),
plain.

A compare reply is lines, then "Answer: ...". The last line before the answer
is the comparing line; the lines before it are the facts, one a side. A wrong
compare answer is, the first that holds (COMPARE_KINDS):

  yesno_flip       the gold is yes or no and the reply is the other one
                   (yesno_flip_to_no: the reply is no)
  gold_form        the reply and the gold share their words one way or the
                   other (agent_reads.same_words) or one holds the other: the
                   gold under another form, which EM counts wrong
  other_side       the gold is written in a fact line: the reply took the
                   other side. With tie, the comparing line says both or the
                   same; with line_named, the reply is named in the
                   comparing line (the line and the answer agree)
  gold_unwritten   the gold is nowhere in the reply: the facts written are
                   not the ones the gold is about, or the question is not
                   a choice between the sides written
  other

The compare table reads the gold from the run's qa.csv (answer_gold), so it
needs no data file and runs on 2wiki too; a gold alias the qa.csv does not
carry is not used. The string tests are agent_losses.holds after the answer
normalization. Gold is read only to score.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

from src.eval.agent_losses import holds, load_gold, load_run, place_of, reply_of, write
from src.eval.agent_reads import READS, final_guarded, load_questions, read_kind, same_words
from src.eval.agent_traces import load_titles, lookups
from src.eval.answer_metrics import em, normalize

SOURCES = ("compare", "guard", "plain")
COMPARE_KINDS = ("yesno_flip", "gold_form", "other_side", "gold_unwritten", "other")
_ANSWER = re.compile(r"answer:", re.I)
_TIE = re.compile(r"\b(both|same|equal|neither)\b", re.I)


def compared(trace):
    return "+compare" in (trace.get("stop_reason") or "")


def replanned(trace):
    return "+replan" in (trace.get("stop_reason") or "")


def read_source(trace):
    """Which read gave the final answer, one of SOURCES."""
    if compared(trace):
        return "compare"
    return "guard" if final_guarded(trace) else "plain"


def compare_reply(trace):
    """The compare read's reply: the last raw output, when it stood."""
    return trace["raw_outputs"][-1] if compared(trace) and trace.get("raw_outputs") else ""


def compare_parts(text):
    """(fact lines, comparing line) of a compare reply, the text before its
    last "Answer:" split into non-empty lines."""
    parts = _ANSWER.split(text)
    body = _ANSWER.pattern.join(parts[:-1]) if len(parts) > 1 else text
    lines = [ln.strip(" *-") for ln in body.splitlines() if ln.strip(" *-")]
    if not lines:
        return [], ""
    return lines[:-1], lines[-1]


def compare_kind(pred, golds, text):
    """(one of COMPARE_KINDS, tie, line_named) for a wrong compare answer."""
    facts, line = compare_parts(text)
    tie = bool(_TIE.search(line))
    named = holds(line, pred)
    if all(normalize(g) in ("yes", "no") for g in golds):
        return ("yesno_flip" if normalize(pred) in ("yes", "no") else "other"), tie, named
    if reply_of(pred, golds) in ("inside_gold", "around_gold") or any(same_words(pred, g) for g in golds):
        return "gold_form", tie, named
    if any(holds(f, g) for f in facts for g in golds):
        return "other_side", tie, named
    if not any(holds(text, g) for g in golds):
        return "gold_unwritten", tie, named
    return "other", tie, named


def reads_table(rows, traces, gold, titles, questions, control=None):
    """The read losses of a run by SOURCES x READS (one row per pair with any)."""
    ids = [i for i in rows if not float(rows[i]["em"]) and place_of(traces[i], *gold[i]) == "in_context"]
    out, info = [], {}
    for i in ids:
        src = read_source(traces[i])
        kind = read_kind(rows[i]["answer_pred"], gold[i][0], questions[i], titles[i], traces[i],
                         gold[i][1], rows[i]["qtype"])
        subs = lookups(traces[i])
        last_right = bool(subs) and any(em(subs[-1]["sub_answer"], g) for g in gold[i][0])
        carried = None
        if control is not None:
            crow, ctr = control
            carried = (i in crow and not float(crow[i]["em"])
                       and place_of(ctr[i], *gold[i]) == "in_context")
        info[i] = (src, kind, replanned(traces[i]), last_right, carried)
    for src in SOURCES + ("all",):
        for kind in READS + ("all",):
            qs = [i for i in ids if src in ("all", info[i][0]) and kind in ("all", info[i][1])]
            if not qs:
                continue
            out.append({"source": src, "kind": kind, "n": len(qs),
                        "bridge": sum(rows[i]["qtype"] == "bridge" for i in qs),
                        "comparison": sum(rows[i]["qtype"] == "comparison" for i in qs),
                        "replanned": sum(info[i][2] for i in qs),
                        "last_lookup_gold": sum(info[i][3] for i in qs),
                        "wrong_in_control": "" if control is None else sum(bool(info[i][4]) for i in qs)})
    return out


def compare_table(run, rows, traces):
    """One row for a run's compare reads: n, right, wrong by COMPARE_KINDS."""
    ids = [i for i in rows if compared(traces[i])]
    wrong = [i for i in ids if not float(rows[i]["em"])]
    kinds = {i: compare_kind(rows[i]["answer_pred"], [rows[i]["answer_gold"]], compare_reply(traces[i]))
             for i in wrong}
    row = {"run": run, "n": len(ids), "right": len(ids) - len(wrong),
           "em": round((len(ids) - len(wrong)) / len(ids), 4) if ids else "",
           "comparison": sum(rows[i]["qtype"] == "comparison" for i in ids),
           "wrong": len(wrong)}
    for k in COMPARE_KINDS:
        row[k] = sum(kinds[i][0] == k for i in wrong)
    row["other_side_tie"] = sum(kinds[i][0] == "other_side" and kinds[i][1] for i in wrong)
    row["other_side_line_named"] = sum(kinds[i][0] == "other_side" and kinds[i][2] for i in wrong)
    row["yesno_flip_to_no"] = sum(kinds[i][0] == "yesno_flip" and normalize(rows[i]["answer_pred"]) == "no"
                                  for i in wrong)
    row["facts_not_two"] = sum(len(compare_parts(compare_reply(traces[i]))[0]) != 2 for i in ids)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the run whose read losses are counted")
    ap.add_argument("--control", default=None, help="the same system without the changes, same ids")
    ap.add_argument("--compare-runs", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", nargs="+", default=["data/processed/hotpotqa_dev.jsonl"])
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    rows, traces = load_run(args.results, args.run)
    gold = load_gold(args.data, rows)
    titles = load_titles(args.data, rows)
    questions = load_questions(args.data, rows)
    control = load_run(args.results, args.control) if args.control else None
    out = Path(args.results) / args.out
    tabs = {"reads": reads_table(rows, traces, gold, titles, questions, control),
            "compare": [compare_table(r, *load_run(args.results, r)) for r in args.compare_runs]}
    for name, t in tabs.items():
        if not t:
            continue
        write(f"{out}_{name}.csv", t)
        print(f"== {name}")
        w = csv.DictWriter(sys.stdout, fieldnames=list(t[0]))
        w.writeheader()
        w.writerows(t)


if __name__ == "__main__":
    main()
