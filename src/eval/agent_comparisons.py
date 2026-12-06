"""The agent on comparison questions, against the runs it is compared with,
read from committed runs with no model (docs/plan.md, Stage 6b, From the
traces; the comparison item of Next).

    python -m src.eval.agent_comparisons --out agent_comparisons_hotpot_explore \
        --agent orchestrator_guard_wide_unsup_keepans_thin_hotpot_explore \
        --runs a0=orchestrator_hotpot_explore it=hybrid_ircot_guard_titles_unsup_hotpot_explore

On 4 Nov the main agent was +0.104 over the single agent on the 96
comparison questions of the explore fold, the reason it was built (one
notebook holding both compared entities). Preregistration 3 found the round 4
agent level with ircot on the 412 held-out comparison questions. This module
splits the comparison questions by what the gold is (KINDS) and reads, for
the agent and each other run on the same ids, how often what it read held
both gold paragraphs, and what its wrong replies were. Writes:

  results/<out>_kinds.csv  one row per kind and run: EM, the share whose read
                           context had a sentence of both gold paragraphs
                           (paras2) and EM with and without that; for the
                           other runs, paired against the agent on the same
                           ids: won and lost, exact McNemar, the EM
                           difference with a paired bootstrap interval, and
                           of the lost (agent wrong, run right) how many had
                           fewer gold paragraphs in the agent's read than in
                           the run's
  results/<out>_wrong.csv  each run's wrong comparison answers by kind and
                           reply (REPLIES), with how many had both gold
                           paragraphs read; for the main agents also how many
                           plans were parallel or one lookup, and how many had
                           a lookup come back with a non-answer

KINDS, from the gold and the question's wording (gold read only to place):

  yesno   the gold is yes or no ("Were A and B of the same nationality?")
  named   the gold string is in the question: one of the two compared
          things ("Who is older, A or B?")
  long    the gold string is not in the question but one of its words is:
          nearly always one compared thing written out in full, "Darren
          Stanley Hayes" for "Who was born first, Anais Lameche or Darren
          Hayes?" (a word test, so a shared attribute that repeats a word of
          the question lands here too)
  other   neither: a shared attribute ("What nationality were both A and B?")

REPLIES of a wrong answer: flip (yes for no or no for yes), not_yesno (a span
to a yes/no gold), yesno (yes or no to a span gold), gold_form (a span inside
or around the gold, or a reply whose last word is a word of the gold: "Darren
Hayes" for "Darren Stanley Hayes"), other_named (a different string of the
question: for named and long mostly the other compared thing), outside
(anything else). gold_form under named and long is the right thing in another
form, which EM does not credit and the agent cannot see.

What was read: the agent's notebook, or everything retrieved when the final
read fell back to it (agent_losses.place_of); for any other run, everything
retrieved. A gold paragraph counts as read when one of its sentences was,
which says nothing about whether the sentence with the compared value was.
"""
import argparse
import csv
import sys
from pathlib import Path

from src.eval.agent_losses import load_gold, load_run, reply_of, write
from src.eval.agent_reads import load_questions
from src.eval.agent_traces import (is_non_answer, load_titles, lookups, plan_shape, plan_step,
                                   title_of, words)
from src.eval.answer_metrics import normalize
from src.eval.stats import mcnemar, paired_bootstrap

KINDS = ("yesno", "named", "long", "other")
REPLIES = ("flip", "not_yesno", "yesno", "other_named", "gold_form", "outside")


def kind_of(golds, question):
    gs = [normalize(g) for g in golds if normalize(g)]
    if gs and all(g in ("yes", "no") for g in gs):
        return "yesno"
    q = f" {normalize(question)} "
    if any(f" {g} " in q for g in gs):
        return "named"
    qw = words(question)
    return "long" if any(w in qw for g in gs for w in _content(g)) else "other"


def _content(text):
    return {w for w in words(text) if len(w) > 2}


def reply_kind(pred, golds, question, kind):
    """What a wrong reply to a comparison question was (one of REPLIES)."""
    p = normalize(pred)
    if kind == "yesno":
        return "flip" if p in ("yes", "no") else "not_yesno"
    if p in ("yes", "no"):
        return "yesno"
    if reply_of(pred, golds) in ("inside_gold", "around_gold"):
        return "gold_form"
    last = p.split()[-1] if p else ""
    if last and any(last in _content(g) for g in golds):
        return "gold_form"
    if p and f" {p} " in f" {normalize(question)} ":
        return "other_named"
    return "outside"


def read_ids(trace, agent):
    """Chunk ids the answer was read from."""
    retrieved = {c for h in trace.get("hops", []) for c in h.get("retrieved", [])}
    if not agent:
        return retrieved
    stop = trace.get("stop_reason") or ""
    if "+thin" in stop or "+fallback" in stop:
        return retrieved
    return set(trace.get("notebook") or retrieved)


def paras_read(trace, titles, agent):
    """How many of the gold paragraphs (titles) have a sentence in what was read."""
    got = {title_of(c) for c in read_ids(trace, agent)}
    return sum(t in got for t in titles)


def facts(rows, traces, gold, titles, questions, agent):
    """{id: dict} for the comparison questions of one run."""
    out = {}
    for i, r in rows.items():
        if r["qtype"] != "comparison":
            continue
        golds, q, t = gold[i][0], questions[i], traces[i]
        kind = kind_of(golds, q)
        right = bool(float(r["em"]))
        f = {"kind": kind, "right": right, "paras": paras_read(t, titles[i], agent),
             "n_paras": len(titles[i]),
             "reply": None if right else reply_kind(r["answer_pred"], golds, q, kind)}
        if agent and any(s.get("role") == "planner" for s in t.get("steps", [])):
            subs = lookups(t)
            f["shape"] = plan_shape(plan_step(t)["plan"])
            f["non_answer"] = any(is_non_answer(s["sub_answer"], s["sub_question"]) for s in subs)
        out[i] = f
    return out


def _both(f):
    return f["paras"] >= min(2, f["n_paras"])


def _em(qs, f):
    return round(sum(f[i]["right"] for i in qs) / len(qs), 4) if qs else ""


def kinds_table(agent_name, af, others):
    """others: {name: facts on the same ids}."""
    rows = []
    for kind in KINDS + ("all",):
        qs = [i for i in af if kind in ("all", af[i]["kind"])]
        if not qs:
            continue
        for name, f in [(agent_name, af)] + list(others.items()):
            both = [i for i in qs if _both(f[i])]
            row = {"kind": kind, "run": name, "n": len(qs), "right": sum(f[i]["right"] for i in qs),
                   "em": _em(qs, f), "paras2": len(both),
                   "paras2_share": round(len(both) / len(qs), 4),
                   "em_paras2": _em(both, f), "em_paras_lt2": _em([i for i in qs if i not in both], f)}
            if f is not af:
                a = [int(af[i]["right"]) for i in qs]
                b = [int(f[i]["right"]) for i in qs]
                lost, won, p = mcnemar(b, a)          # won: agent right, run wrong
                d, lo, hi = paired_bootstrap(b, a)
                lost_ids = [i for i in qs if f[i]["right"] and not af[i]["right"]]
                row.update({"won": won, "lost": lost, "p": round(p, 4), "d_em": round(d, 4),
                            "d_em_lo": round(lo, 4), "d_em_hi": round(hi, 4),
                            "lost_fewer_paras": sum(af[i]["paras"] < f[i]["paras"] for i in lost_ids)})
            rows.append(row)
    return rows


def wrong_table(runs):
    """runs: [(name, facts)]; plan columns for runs with a plan only."""
    rows = []
    for name, f in runs:
        wrong = [i for i in f if not f[i]["right"]]
        planned = any("shape" in f[i] for i in f)
        for kind in KINDS + ("all",):
            for rep in REPLIES + ("all",):
                qs = [i for i in wrong if kind in ("all", f[i]["kind"]) and rep in ("all", f[i]["reply"])]
                if not qs:
                    continue
                row = {"run": name, "kind": kind, "reply": rep, "n": len(qs),
                       "paras2": sum(_both(f[i]) for i in qs)}
                if planned:
                    row.update({"parallel": sum(f[i].get("shape") == "parallel" for i in qs),
                                "one": sum(f[i].get("shape") == "one" for i in qs),
                                "non_answer": sum(f[i].get("non_answer", False) for i in qs)})
                rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, help="the main agent's run (a+b pools folds)")
    ap.add_argument("--runs", nargs="+", default=[], help="name=run, read on the same ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", nargs="+", default=["data/processed/hotpotqa_dev.jsonl"])
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    rows, traces = load_run(args.results, args.agent)
    ids = [i for i, r in rows.items() if r["qtype"] == "comparison"]
    gold = load_gold(args.data, ids)
    titles = load_titles(args.data, ids)
    questions = load_questions(args.data, ids)
    af = facts({i: rows[i] for i in ids}, traces, gold, titles, questions, agent=True)
    others = {}
    for spec in args.runs:
        name, run = spec.split("=", 1)
        r2, t2 = load_run(args.results, run)
        missing = set(ids) - set(r2)
        if missing:
            sys.exit(f"{run} lacks {len(missing)} of the agent's comparison ids")
        others[name] = facts({i: r2[i] for i in ids}, t2, gold, titles, questions,
                             agent=run.startswith(("orchestrator", "agent_")))
    out = Path(args.results) / args.out
    tables = (("kinds", kinds_table("agent", af, others)),
              ("wrong", wrong_table([("agent", af)] + list(others.items()))))
    for name, t in tables:
        write(f"{out}_{name}.csv", t)
        print(f"== {name}")
        w = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for r in t for k in r)),
                           restval="")
        w.writeheader()
        w.writerows(t)


if __name__ == "__main__":
    main()
