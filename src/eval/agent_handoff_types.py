"""Whether an answer handed to a later lookup is the kind of thing its lookup
asked for, read from committed runs with no model (docs/plan.md, Stage 6b,
From the traces, 29 Dec).

    python -m src.eval.agent_handoff_types \
        --run orchestrator_guard_wide_unsup_keepans_thin_replan_compare_hotpot_explore \
        --control orchestrator_guard_wide_unsup_keepans_thin_hotpot_explore \
        --out agent_handoff_types_dev6_hotpot_explore

The 27 Dec count (src/eval/agent_handoffs.py) found that a handoff fails on
this agent not by losing its support but by carrying the wrong thing with
support: 76 questions hand on an answer off the gold path, 63 of them with a
kept sentence behind every handoff, and it said a check there would have to
judge the answer against the lookup. This asks how far the cheapest such
judgment reaches, one that reads only the lookup's wording and the answer's
form. Each handoff (agent_handoffs.handoffs) gets one CHECK, the first that
holds (gold-free):

  in_lookup      the lookup that produced the answer already holds the
                 answer's string: it names its own subject back ("Who is the
                 English actor Kris Marshall?" -> Kris Marshall)
  in_question    the question holds the answer's string and the lookup does
                 not: an entity the question gave, handed on as if found
  type_mismatch  expected_type of the lookup against answer_form of the
                 answer: a date or number asked and words handed on; a
                 person, place or other asked and a bare date, number or
                 yes/no handed on; a yes/no asked and no yes/no handed on
  pass           none of these

expected_type reads the lookup's wording: yes/no by the answer guard's rule
(agent_traces.looks_yesno), else the earliest of a number cue ("how many",
"what population"), a date cue ("when", "what year"), a place cue ("where",
"which country") and a person cue ("who"); else other, which is most "what"
and "which <noun>" lookups, whose type the wording names only as a noun
this check does not read. answer_form: yesno, date_number (digits, a month or
a number word, with no other content word), mixed (those with words) or
words. A mixed answer passes every type.

on_path and the outcome are agent_handoffs' (gold read only for them).

Writes:

  results/<out>_rows.csv       one row per handoff of the run: agent_handoffs'
                               row (no gold text) plus expected, form, check
  results/<out>_checks.csv     for the run and the control apart, by expected
                               type and CHECK: handoffs, on_path, off_path,
                               the questions they are in, EM and wrong by
                               place over those questions
  results/<out>_questions.csv  for the run and the control apart, the
                               questions with a handoff, split by whether some
                               handoff fails a check (flagged) or none does
                               (passed), and within the questions with some
                               handoff off path; EM in both runs on the same
                               ids, won and lost

A check that flags acts on a question, not on a wrong answer: what it would
do to the outcome needs a run. Splits are chosen by the lookups on different
questions, so EM across them is not a comparison.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

from src.eval.agent_handoffs import handoff_rows
from src.eval.agent_losses import PLACES, holds, load_gold, load_run, write
from src.eval.agent_plans import same_plans
from src.eval.agent_traces import load_titles, looks_yesno, plan_step

TYPES = ("yesno", "number", "date", "place", "person", "other")
FORMS = ("yesno", "date_number", "mixed", "words")
CHECKS = ("in_lookup", "in_question", "type_mismatch", "pass")

_CUES = (("number", r"\bhow (many|much|old|long|tall|far|big|large|high|wide|deep)\b"
                    r"|\bwhat (number|percentage|population|age)\b"),
         ("date", r"\bwhen\b|\b(what|which) (years?|dates?|decades?|century|centuries|months?|days?)\b"
                  r"|\bin (what|which) (year|decade|century)\b"),
         ("place", r"\bwhere\b|\b(what|which) (country|city|state|town|county|province|region"
                   r"|nation|island|continent)\b"),
         ("person", r"\bwho(m|se)?\b"))
_MONTHS = (r"\b(january|february|march|april|may|june|july|august|september|october"
           r"|november|december)\b")
_NUMBER_WORDS = (r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty"
                 r"|thirty|forty|fifty|hundred|thousand|million|billion|dozen)\b")
_FILLER = {"the", "a", "an", "of", "in", "on", "about", "approximately", "around", "and", "to",
           "or", "s", "th", "st", "nd", "rd", "bc", "ad", "century", "year", "years", "decade",
           "old", "people", "inhabitants", "residents"}


def expected_type(lookup):
    """One of TYPES from the lookup's wording alone."""
    if looks_yesno(lookup):
        return "yesno"
    best = None
    for name, cue in _CUES:
        m = re.search(cue, lookup, re.I)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    return best[1] if best else "other"


def answer_form(answer):
    """One of FORMS for a handed-on answer."""
    s = answer.strip().lower()
    if re.sub(r"[^a-z]", "", s) in ("yes", "no"):
        return "yesno"
    rest = re.sub(_NUMBER_WORDS, " ", re.sub(_MONTHS, " ", s))
    content = [w for w in re.sub(r"[^a-z ]", " ", rest).split() if w not in _FILLER]
    if re.search(r"\d", s) or re.search(_MONTHS, s) or re.search(_NUMBER_WORDS, s):
        return "mixed" if content else "date_number"
    return "words"


def mismatched(expected, form):
    if form == "mixed":
        return False
    if expected == "yesno":
        return form != "yesno"
    if expected in ("date", "number"):
        return form != "date_number"
    return form in ("date_number", "yesno")


def check_of(lookup, answer, question):
    """One of CHECKS, the first that holds."""
    if holds(lookup, answer):
        return "in_lookup"
    if holds(question, answer):
        return "in_question"
    if mismatched(expected_type(lookup), answer_form(answer)):
        return "type_mismatch"
    return "pass"


def typed(hs, traces):
    """agent_handoffs rows -> the same rows with expected, form and check."""
    out = []
    for h in hs:
        q = plan_step(traces[h["id"]]).get("question", "")
        out.append({**h, "expected": expected_type(h["lookup"]), "form": answer_form(h["answer"]),
                    "check": check_of(h["lookup"], h["answer"], q)})
    return out


def _over(name, sel, extra):
    qs = {h["id"]: h["outcome"] for h in sel}
    right = sum(o == "right" for o in qs.values())
    row = {"run": name, **extra, "handoffs": len(sel), "on_path": sum(h["on_path"] for h in sel),
           "off_path": sum(not h["on_path"] for h in sel), "questions": len(qs), "right": right,
           "em": round(right / len(qs), 4) if qs else ""}
    for p in PLACES:
        row[f"wrong_{p}"] = sum(o == p for o in qs.values())
    return row


def checks_table(groups):
    """groups: [(name, typed rows)] -> rows by expected type and CHECK."""
    out = []
    for name, hs in groups:
        for e in TYPES + ("all",):
            for c in CHECKS + ("all",):
                sel = [h for h in hs if e in ("all", h["expected"]) and c in ("all", h["check"])]
                if sel or "all" in (e, c):
                    out.append(_over(name, sel, {"expected": e, "check": c}))
    return out


SPLITS = ("flagged", "passed", "all")


def questions_table(groups):
    """groups: [(name, typed rows, {id: right} of this run, {id: right} of the
    other run)] -> rows by scope (every question with a handoff, or those with
    some handoff off path) and split."""
    out = []
    for name, hs, right, other in groups:
        by = {}
        for h in hs:
            by.setdefault(h["id"], []).append(h)
        for scope in ("all", "off_path"):
            ids = [i for i, v in by.items() if scope == "all" or not all(h["on_path"] for h in v)]
            for s in SPLITS:
                qs = [i for i in ids if s == "all"
                      or (s == "flagged") == any(h["check"] != "pass" for h in by[i])]
                n = len(qs)
                out.append({"run": name, "scope": scope, "split": s, "n": n,
                            "em": round(sum(right[i] for i in qs) / n, 4) if n else "",
                            "em_other": round(sum(other[i] for i in qs) / n, 4) if n else "",
                            "won": sum(right[i] and not other[i] for i in qs),
                            "lost": sum(other[i] and not right[i] for i in qs)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", nargs="+", default=["data/processed/hotpotqa_dev.jsonl"])
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    rows, traces = load_run(args.results, args.run)
    base_rows, base_traces = load_run(args.results, args.control)
    assert set(rows) == set(base_rows), "the two runs must hold the same questions"
    differ = same_plans(traces, base_traces)
    if differ:
        sys.exit(f"{len(differ)} plans differ between {args.run} and {args.control}, e.g. {differ[0]}")
    gold = load_gold(args.data, rows)
    titles = load_titles(args.data, rows)
    run_h = typed(handoff_rows(rows, traces, gold, titles), traces)
    base_h = typed(handoff_rows(base_rows, base_traces, gold, titles), base_traces)
    right = {i: bool(float(r["em"])) for i, r in rows.items()}
    base_right = {i: bool(float(r["em"])) for i, r in base_rows.items()}
    out = Path(args.results) / args.out
    tables = (("rows", run_h),
              ("checks", checks_table([("run", run_h), ("control", base_h)])),
              ("questions", questions_table([("run", run_h, right, base_right),
                                             ("control", base_h, base_right, right)])))
    for name, t in tables:
        write(f"{out}_{name}.csv", t)
        if name != "rows":
            print(f"== {name}")
            w = csv.DictWriter(sys.stdout, fieldnames=list(t[0]))
            w.writeheader()
            w.writerows(t)


if __name__ == "__main__":
    main()
