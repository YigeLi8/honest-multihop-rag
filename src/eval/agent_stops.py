"""How many of the main agent's calls come after the answer was already in
hand, read from committed runs with no model (docs/plan.md, Stage 6b, From
the traces, 30 Dec).

    python -m src.eval.agent_stops \
        --run orchestrator_guard_wide_unsup_keepans_thin_replan_compare_hotpot_explore \
        --control orchestrator_guard_wide_unsup_keepans_thin_hotpot_explore \
        --out agent_stops_dev6_hotpot_explore

Every model call of the agent is one step of its trace (the plan, each keep
step, each lookup's answer, each follow-up of B10) or one of the final
reads after the last step (the final read and the guard's second read);
the trace's steps and the run's gen_calls agree on every question, which
is checked. Walking the steps in order, the calls through a step are its
position counted from 1; the calls after it are gen_calls minus that.

Three points in a question's walk, each blank when it never comes:

  stated  the step whose lookup answer first equals the final answer after
          normalization (gold-free): from there on the agent already had
          its final answer, and what followed did not change it
  answered  the step whose lookup answer first equals a gold answer
            (gold-derived, read only to score)
  kept    the step after which a kept sentence (a keep step's or B8's)
          first holds a gold answer string (agent_losses.holds; gold-derived)

Writes:

  results/<out>_rows.csv     one row per question of the run: question
                             type, plan shape, lookups, the lookup that
                             stated the final answer, calls, final-read
                             calls, the calls after each point, outcome
                             (right or the place of the wrong answer). No
                             gold text.
  results/<out>_stops.csv    for the run and the control apart, by group
                             (all, by question type, by plan shape) and
                             outcome: questions, mean calls, how many reach
                             each point and the mean calls after it, and
                             answered_lost (a lookup answered the gold and
                             the final answer is wrong)

What the counts cannot show: calls after "stated" are what a stop that
already knew the final answer would save, and no stop knows that; the
later lookups may be what made the final read trust the answer, so a
question that stated early is not one that could have stopped early. The
string tests are exact after normalization, so an answer under another form
counts as not stated. The groups are chosen by the planner on different
questions, so means across them are no comparison.
"""
import argparse
import csv
import sys
from pathlib import Path

from src.eval.agent_losses import PLACES, holds, load_gold, load_run, place_of, write
from src.eval.agent_traces import plan_shape, plan_step
from src.eval.answer_metrics import normalize

OUTCOMES = ("right",) + PLACES
POINTS = ("stated", "answered", "kept")


def walk(trace, golds, texts):
    """{point: calls through the step where it first holds, or None}, the
    number of steps (one call each) and the lookup (from 1) that stated the
    final answer, or None."""
    final = normalize(trace.get("answer_pred") or "")
    gs = {normalize(g) for g in golds if normalize(g)}
    kept, at, k, by = set(), dict.fromkeys(POINTS), 0, None
    steps = trace.get("steps", [])
    for n, s in enumerate(steps, 1):
        kept.update(s.get("kept") or [])
        if "sub_answer" in s:
            k += 1
            a = normalize(s["sub_answer"] or "")
            if a and at["stated"] is None and a == final:
                at["stated"], by = n, k
            if a and at["answered"] is None and a in gs:
                at["answered"] = n
        if at["kept"] is None and any(holds(texts[c], g) for c in kept if c in texts for g in golds):
            at["kept"] = n
    return at, len(steps), by


def stop_rows(rows, traces, gold):
    out = []
    for i, r in rows.items():
        t = traces[i]
        calls = int(float(r["gen_calls"]))
        at, n_steps, by = walk(t, *gold[i])
        assert calls >= n_steps + 1, f"{i}: {calls} calls for {n_steps} steps and a final read"
        row = {"id": i, "qtype": r["qtype"], "shape": plan_shape(plan_step(t)["plan"]),
               "lookups": sum("sub_answer" in s for s in t.get("steps", [])),
               "stated_by": "" if by is None else by, "calls": calls, "final_calls": calls - n_steps,
               "outcome": "right" if float(r["em"]) else place_of(t, *gold[i])}
        for p in POINTS:
            row[f"after_{p}"] = "" if at[p] is None else calls - at[p]
        out.append(row)
    return out


def _mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 3) if xs else ""


def groups_of(row):
    return ("all", f"qtype={row['qtype']}", f"shape={row['shape']}")


def stops_table(named):
    """named: [(run name, stop rows)] -> rows by group and outcome."""
    out = []
    for name, rs in named:
        keys = []
        for r in rs:
            keys += [g for g in groups_of(r) if g not in keys]
        for g in keys:
            for o in OUTCOMES + ("all",):
                sel = [r for r in rs if g in groups_of(r) and o in ("all", r["outcome"])]
                if not sel:
                    continue
                row = {"run": name, "group": g, "outcome": o, "n": len(sel),
                       "calls": _mean(r["calls"] for r in sel),
                       "final_calls": _mean(r["final_calls"] for r in sel)}
                for p in POINTS:
                    got = [r[f"after_{p}"] for r in sel if r[f"after_{p}"] != ""]
                    row[p] = len(got)
                    row[f"after_{p}"] = _mean(got)
                row["answered_lost"] = sum(r["after_answered"] != "" and r["outcome"] != "right" for r in sel)
                out.append(row)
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
    gold = load_gold(args.data, rows)
    run_s = stop_rows(rows, traces, gold)
    base_s = stop_rows(base_rows, base_traces, gold)
    out = Path(args.results) / args.out
    stops = stops_table([("run", run_s), ("control", base_s)])
    write(f"{out}_rows.csv", run_s)
    write(f"{out}_stops.csv", stops)
    w = csv.DictWriter(sys.stdout, fieldnames=list(stops[0]))
    w.writeheader()
    w.writerows(r for r in stops if r["group"] in ("all", "shape=one", "shape=chain", "shape=parallel"))


if __name__ == "__main__":
    main()
