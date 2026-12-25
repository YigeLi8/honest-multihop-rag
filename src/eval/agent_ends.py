"""How the main agent's lookups ended, against the outcome, read from committed
runs with no model (docs/plan.md, Stage 6b, From the traces, 25 Dec).

    python -m src.eval.agent_ends \
        --run orchestrator_guard_wide_unsup_keepans_thin_replan_compare_hotpot_explore \
        --control orchestrator_guard_wide_unsup_keepans_thin_hotpot_explore \
        --out agent_ends_dev6_hotpot_explore

The plan item of Next asks about the cap of three lookups cutting the last one
off and about lookups that restate the question. Under pipeline.replan (B10)
the cap is met two ways: the planner lists more than three lookups and the
rest are dropped (as before B10), or a one-lookup plan has lookups added until
there are three in all and the planner is not asked again. Writes:

  results/<out>_ends.csv   question type by END: EM in the run and in the
                           control on the same ids, won and lost between them,
                           the wrong answers by place (agent_losses.PLACES),
                           mean lookups, the last lookup restating the
                           question (agent_plans.RESTATE), some lookup back
                           with the gold, the final answer equal to the last
                           lookup's, the last lookup's answer not an answer,
                           added lookups and how many are echoes
                           (agent_drops.is_echo; with_echo: questions with at
                           least one, and how many of them right), the
                           planner's first reply already holding the gold
                           string (plan_gold), and an added lookup naming it
                           (added_gold)
  results/<out>_cap.csv    one row per question whose lookups met the cap
                           (cut, added_cap): its lookups as asked with their
                           answers, the follow-up replies, and the outcome in
                           the run and the control. The gold is not written
                           (a lookup's answer or the prediction may be it).

END, gold-free, in this order:

  cut            the planner listed more lookups than the cap kept
  planned        two lookups or more planned and run as planned (B10 never
                 asks about these)
  off            one lookup and no follow-up step (a run without B10)
  done           the follow-up said DONE at once
  refused        the follow-up at once named nothing new (a lookup already
                 asked, or a reply that could not be read)
  added_done     lookups added, then DONE
  added_refused  lookups added, then a reply that named nothing new
  added_cap      lookups added until three in all; the planner was not asked
                 again, so whether a fourth was missing is not in the trace

plan_gold: the planner's first reply holds a gold answer string that the
question does not; yes/no golds are left out. The plan is written before
anything is read, so a lookup that later "finds" such a string may have
brought it (paper log, 25 Dec, 2612.40000). added_gold: a lookup the follow-up
added holds one, which is an earlier lookup's answer pasted on (the planner has
seen the answers by then), so it says the follow-up asked past a found answer.
Both are string tests after normalization: a gold under another form does not
count, and a short gold can sit inside a longer name.

Gold is read only to score and place. ENDs are reached on different questions
(the planner and the follow-up choose them), so EM across ENDs is not a
comparison; run against control within an END is paired on identical
questions and plans (the script stops if a plan differs).
"""
import argparse
import csv
import sys
from pathlib import Path

from src.eval.agent_drops import follow_ups, is_echo
from src.eval.agent_echoes import echo_of, sub_right
from src.eval.agent_losses import PLACES, holds, load_gold, load_run, place_of, write
from src.eval.agent_plans import restate_of, same_plans
from src.eval.agent_traces import is_non_answer, lookups, plan_cut, plan_step
from src.eval.answer_metrics import normalize

ENDS = ("cut", "planned", "off", "done", "refused", "added_done", "added_refused", "added_cap")
CAP = 3


def end_of(trace, cap=CAP):
    """One of ENDS for a question's lookups (gold-free)."""
    if plan_cut(trace):
        return "cut"
    plan, subs, asks = plan_step(trace)["plan"], lookups(trace), follow_ups(trace)
    if len(plan) >= 2:
        return "planned"
    if not asks:
        return "off"
    last_done = normalize(asks[-1].get("reply", "")).startswith("done")
    if len(subs) <= max(len(plan), 1):
        return "done" if last_done else "refused"
    # the planner is asked after every lookup until the cap; one ask fewer than
    # lookups means the last lookup was the cap's and nothing was asked after it
    if len(subs) >= cap and len(asks) < len(subs):
        return "added_cap"
    return "added_done" if last_done else "added_refused"


def outcome(row, trace, gold):
    return "right" if float(row["em"]) else place_of(trace, *gold)


def gold_in(text, question, golds):
    """text holds a gold string the question does not (yes/no golds left out)."""
    return any(normalize(g) not in ("yes", "no") and not holds(question, g) and holds(text, g) for g in golds)


def plan_gold(trace, golds):
    """The planner's first reply, written before anything was read, holds a
    gold string the question does not."""
    p = plan_step(trace)
    return gold_in(p.get("reply", ""), p.get("question", ""), golds)


def added_gold(trace, golds):
    """A lookup the follow-up added, as asked, holds a gold string the question
    does not: an earlier lookup came back with it and the planner asked on."""
    p = plan_step(trace)
    added = lookups(trace)[max(len(p["plan"]), 1):]
    return gold_in(" ".join(s["sub_question"] for s in added), p.get("question", ""), golds)


def facts(rows, traces, gold, base_rows, base_traces):
    out = {}
    for i, r in rows.items():
        t, golds = traces[i], gold[i][0]
        subs = lookups(t)
        plan = plan_step(t)["plan"]
        added = [(s["sub_question"], [x["sub_answer"] for x in subs[:k]])
                 for k, s in enumerate(subs) if k >= max(len(plan), 1)]
        out[i] = {"qtype": r["qtype"], "end": end_of(t),
                  "run": outcome(r, t, gold[i]), "control": outcome(base_rows[i], base_traces[i], gold[i]),
                  "n_lookups": len(subs), "restate": restate_of(t), "sub_gold": sub_right(t, golds),
                  "final_last": echo_of(r["answer_pred"], t) == "last",
                  "last_non_answer": bool(subs) and is_non_answer(subs[-1]["sub_answer"], subs[-1]["sub_question"]),
                  "added": len(added), "added_echo": sum(is_echo(a, ans) for a, ans in added),
                  "plan_gold": plan_gold(t, golds), "added_gold": added_gold(t, golds)}
    return out


def ends_table(f):
    out = []
    ids = list(f)
    for qt in sorted({f[i]["qtype"] for i in ids}) + ["all"]:
        for end in ENDS + ("all",):
            qs = [i for i in ids if qt in ("all", f[i]["qtype"]) and end in ("all", f[i]["end"])]
            if not qs:
                continue
            n = len(qs)
            right = [f[i]["run"] == "right" for i in qs]
            base = [f[i]["control"] == "right" for i in qs]
            row = {"qtype": qt, "end": end, "n": n, "right": sum(right),
                   "em": round(sum(right) / n, 4), "em_control": round(sum(base) / n, 4),
                   "won": sum(a and not b for a, b in zip(right, base)),
                   "lost": sum(b and not a for a, b in zip(right, base))}
            for p in PLACES:
                row[f"wrong_{p}"] = sum(f[i]["run"] == p for i in qs)
            row["lookups"] = round(sum(f[i]["n_lookups"] for i in qs) / n, 3)
            row["restate_whole"] = sum(f[i]["restate"] == "whole" for i in qs)
            row["restate_whole_right"] = sum(f[i]["restate"] == "whole" and f[i]["run"] == "right" for i in qs)
            for k in ("sub_gold", "final_last", "last_non_answer", "plan_gold", "added_gold"):
                row[k] = sum(f[i][k] for i in qs)
                row[f"{k}_right"] = sum(f[i][k] and f[i]["run"] == "right" for i in qs)
            row["added_lookups"] = sum(f[i]["added"] for i in qs)
            row["added_echo"] = sum(f[i]["added_echo"] for i in qs)
            row["with_echo"] = sum(f[i]["added_echo"] > 0 for i in qs)
            row["with_echo_right"] = sum(f[i]["added_echo"] > 0 and f[i]["run"] == "right" for i in qs)
            out.append(row)
    return out


def cap_rows(rows, traces, f):
    out = []
    for i in rows:
        if f[i]["end"] not in ("cut", "added_cap"):
            continue
        t = traces[i]
        subs = lookups(t)
        out.append({"id": i, "qtype": f[i]["qtype"], "end": f[i]["end"],
                    "run": f[i]["run"], "control": f[i]["control"],
                    "planned": len(plan_step(t)["plan"]),
                    "lookups_asked": " | ".join(f"{s['sub_question']} = {s['sub_answer']}" for s in subs),
                    "follow_ups": " | ".join(" ".join(a.get("reply", "").split()) for a in follow_ups(t)),
                    "added_echo": f[i]["added_echo"], "last_non_answer": int(f[i]["last_non_answer"]),
                    "answer_pred": rows[i]["answer_pred"]})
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
    f = facts(rows, traces, gold, base_rows, base_traces)
    out = Path(args.results) / args.out
    for name, t in (("ends", ends_table(f)), ("cap", cap_rows(rows, traces, f))):
        write(f"{out}_{name}.csv", t)
        if name == "ends":
            w = csv.DictWriter(sys.stdout, fieldnames=list(t[0]))
            w.writeheader()
            w.writerows(t)


if __name__ == "__main__":
    main()
