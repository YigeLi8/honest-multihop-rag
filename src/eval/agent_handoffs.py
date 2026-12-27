"""What stands behind each answer the main agent pastes into a later lookup,
read from committed runs with no model (docs/plan.md, Stage 6b, From the
traces, 27 Dec).

    python -m src.eval.agent_handoffs \
        --run orchestrator_guard_wide_unsup_keepans_thin_replan_compare_hotpot_explore \
        --control orchestrator_guard_wide_unsup_keepans_thin_hotpot_explore \
        --out agent_handoffs_dev6_hotpot_explore

A lookup's answer reaches the next lookup as a few words through #k, without
the sentences behind it. The dropped and never-retrieved counts (23 and 24
Dec) found a wrong entity upstream pasted on behind 8 of 32 and 6 of 20, and
the paper log (25 Dec, 2612.40097) counts the same thing in other agents as a
claim whose status shifts at a handoff. This counts every handoff, right
answers included, by what its own lookup had behind the answer.

A handoff is a pair (lookup k, later lookup j) where j takes k's answer:

  ref     the plan's lookup j names #k (as planned, before it was filled in)
  added   lookup j is one the planner's follow-up added (B10) and it holds
          lookup k's answer string (the follow-up pasted a found name back)

BACK, what lookup k had behind the answer it handed on, the first that holds
(gold-free):

  non_answer  agent_traces.is_non_answer: empty, a refusal, or yes/no to a
              lookup that does not read as yes/no
  added       the sentence pipeline.keep_answer_sentence (B8) added for the
              answer holds it
  kept        a sentence the lookup kept holds it
  shown       a sentence its searches showed it and it neither kept nor had
              added holds it
  nowhere     no sentence it was shown holds it (a paraphrase, an answer put
              together from two sentences, or one written from nothing)

agent_drops.answer_from gives the last four; non_answer is read first here.
"Holds" is the exact string test after normalization (agent_losses.holds),
so a longer or shorter form of a name shown counts as nowhere. long marks an
answer of eight words or more, mostly a sentence handed on whole.

on_path (gold-derived, read only to score): the handed-on answer shares a
word with a gold paragraph's title that the question does not have
(agent_traces.on_path), so it names an entity the gold evidence is about.
It misses acronyms and other inflections and passes a wrong entity that
shares a word.

Writes:

  results/<out>_rows.csv       one row per handoff in the run: question type,
                               plan shape, k and j (from 1), via, BACK, long,
                               on_path, the question's outcome (right or the
                               place of the wrong answer), the lookup and the
                               answer handed on. No gold text.
  results/<out>_back.csv       for the run and the control apart, by via and
                               BACK: handoffs, long, on_path, the questions
                               they are in, EM and wrong by place over those
                               questions
  results/<out>_questions.csv  for the run and the control apart, the
                               questions with at least one handoff, split by
                               whether every handoff was backed (added or
                               kept) or some was not, and by whether every
                               handed-on answer was on_path or some was not
                               (backed_off_path: both backed and off path);
                               within a split, EM in both runs on the same
                               ids, won and lost

The planner's first reply is the same in both runs (agent_plans.same_plans
is checked), so the ref handoffs are the same pairs; what differs is what
the lookups came back with and the added lookups. Splits are chosen by the
lookups on different questions, so EM across them is not a comparison: an
unbacked answer may be the symptom of a hard question and not its cause.
"""
import argparse
import csv
import sys
from pathlib import Path

from src.eval.agent_drops import answer_from
from src.eval.agent_losses import PLACES, holds, load_gold, load_run, place_of, write
from src.eval.agent_plans import same_plans
from src.eval.agent_traces import _REF, is_non_answer, load_titles, lookups, on_path, plan_shape, plan_step
from src.eval.answer_metrics import normalize

VIA = ("ref", "added")
BACK = ("non_answer", "added", "kept", "shown", "nowhere")
BACKED = ("added", "kept")
OUTCOMES = ("right",) + PLACES


def handoffs(trace):
    """[(k, j, via)] for one trace, 0-based, in the order of j then k."""
    plan, subs = plan_step(trace)["plan"], lookups(trace)
    n = max(len(plan), 1)
    out = []
    for j, s in enumerate(subs):
        if j < n:
            ks = sorted({int(x) - 1 for x in _REF.findall(s.get("planned", ""))})
            out += [(k, j, "ref") for k in ks if 0 <= k < j]
        else:
            asked = s.get("sub_question", "")
            out += [(k, j, "added") for k in range(j)
                    if normalize(subs[k]["sub_answer"]) and holds(asked, subs[k]["sub_answer"])]
    return out


def back_of(trace, k, texts):
    """One of BACK for lookup k's answer."""
    sub = lookups(trace)[k]
    if is_non_answer(sub.get("sub_answer", ""), sub.get("sub_question", "")):
        return "non_answer"
    return answer_from(trace, k, texts)


def outcome(row, trace, gold):
    return "right" if float(row["em"]) else place_of(trace, *gold)


def handoff_rows(rows, traces, gold, titles):
    out = []
    for i in rows:
        t = traces[i]
        question = plan_step(t).get("question", "")
        subs = lookups(t)
        res = outcome(rows[i], t, gold[i])
        for k, j, via in handoffs(t):
            a = subs[k]["sub_answer"]
            out.append({"id": i, "qtype": rows[i]["qtype"], "shape": plan_shape(plan_step(t)["plan"]),
                        "k": k + 1, "j": j + 1, "via": via, "back": back_of(t, k, gold[i][1]),
                        "long": int(len(a.split()) >= 8), "on_path": int(on_path(a, titles[i], question)),
                        "outcome": res, "lookup": subs[k]["sub_question"], "answer": a})
    return out


def back_table(groups):
    """groups: [(name, handoff rows)] -> rows by via and BACK."""
    out = []
    for name, hs in groups:
        for via in VIA + ("all",):
            for b in BACK + ("all",):
                sel = [h for h in hs if via in ("all", h["via"]) and b in ("all", h["back"])]
                if not sel and "all" not in (via, b):
                    continue
                qs = {h["id"]: h["outcome"] for h in sel}
                row = {"run": name, "via": via, "back": b, "handoffs": len(sel),
                       "long": sum(h["long"] for h in sel), "on_path": sum(h["on_path"] for h in sel),
                       "questions": len(qs), "right": sum(o == "right" for o in qs.values()),
                       "em": round(sum(o == "right" for o in qs.values()) / len(qs), 4) if qs else ""}
                for p in PLACES:
                    row[f"wrong_{p}"] = sum(o == p for o in qs.values())
                out.append(row)
    return out


SPLITS = ("backed", "unbacked", "on_path", "off_path", "backed_off_path", "all")


def splits_of(hs):
    """The SPLITS a question with handoffs hs is in: backed when every handoff
    is (added or kept), else unbacked; on_path when every handed-on answer is,
    else off_path; backed_off_path when both backed and off_path."""
    backed = all(h["back"] in BACKED for h in hs)
    path = all(h["on_path"] for h in hs)
    out = {"backed" if backed else "unbacked", "on_path" if path else "off_path", "all"}
    if backed and not path:
        out.add("backed_off_path")
    return out


def questions_table(groups):
    """groups: [(name, handoff rows, {id: right} of this run, {id: right} of the
    other run)] -> rows by split, with the other run on the same ids."""
    out = []
    for name, hs, right, other in groups:
        by = {}
        for h in hs:
            by.setdefault(h["id"], []).append(h)
        split = {i: splits_of(v) for i, v in by.items()}
        for s in SPLITS:
            qs = [i for i in by if s in split[i]]
            n = len(qs)
            out.append({"run": name, "split": s, "n": n,
                        "em": round(sum(right[i] for i in qs) / n, 4) if n else "",
                        "em_other": round(sum(other[i] for i in qs) / n, 4) if n else "",
                        "won": sum(right[i] and not other[i] for i in qs),
                        "lost": sum(other[i] and not right[i] for i in qs),
                        "on_path_all": sum(all(h["on_path"] for h in by[i]) for i in qs)})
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
    run_h = handoff_rows(rows, traces, gold, titles)
    base_h = handoff_rows(base_rows, base_traces, gold, titles)
    right = {i: bool(float(r["em"])) for i, r in rows.items()}
    base_right = {i: bool(float(r["em"])) for i, r in base_rows.items()}
    out = Path(args.results) / args.out
    tables = (("rows", run_h),
              ("back", back_table([("run", run_h), ("control", base_h)])),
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
