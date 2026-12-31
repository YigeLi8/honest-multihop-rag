"""What the reader already answers with no retrieval, across the main agent's
outcomes, read from committed runs with no model (docs/plan.md, Stage 6b,
From the traces, 31 Dec).

    python -m src.eval.agent_known \
        --run orchestrator_guard_wide_unsup_keepans_thin_replan_compare_hotpot_explore \
        --control orchestrator_guard_wide_unsup_keepans_thin_hotpot_explore \
        --closed closed_book_hotpot_dev \
        --out agent_known_dev6_hotpot_explore

The closed-book run (`configs/closed_book.yaml`, the same generator with no
context) is Part A's control behind the "answer right, gold evidence
incomplete" cell. Here it is put beside the agent: a question the closed-book
reader gets right may be one the agent gets right from memory, whatever its
lookups found. The paper log (31 Dec, 2612.47719) finds that most of what
looks like recovery from a wrong value handed down a tool chain is the model
knowing the answer; this asks how much of the agent's right answers, its
cell, its moves against the control and its right answers after an off-path
handoff sit on questions the closed-book reader already answers.

Per question (gold-derived fields read only to score and place):

  outcome      right, or the place of the wrong answer (agent_losses.place_of)
  complete     the run's retrieval_correct: every gold sentence retrieved
  cell         right with complete 0 (the agent's own illusion cell)
  closed       the closed-book run's em on the same id
  handoff      none, on_path or off_path: whether the question has a handoff
               (agent_handoffs) and whether every handed-on answer is on the
               gold path
  move         against the control on the same id: won, lost, both, neither

Yes/no gold answers are a coin the closed-book reader can call (it says
yes or no to every one), so every table is also given for span answers
alone, which is the reading that means something.

Writes:

  results/<out>_rows.csv    one row per question: type, answer type, plan
                            shape, outcome, complete, closed, handoff, and
                            move when a control is given. No gold text.
  results/<out>_known.csv   for the run (and the control) apart, by group
                            (all, question type, plan shape, handoff) over
                            all answers and span answers: per outcome and
                            for the cell, questions and closed-book right
  results/<out>_moves.csv   by move, all and span: questions and closed-book
                            right (only with a control)

What the counts cannot show: a question the closed-book reader answers is
one the model can answer from memory, not one the agent did; the agent read
evidence, and its right answer may come from it. A closed-book miss does not
mean the model does not know: the bare question is a different prompt from
the agent's final read. The closed-book run is one greedy reply. Groups are
chosen by the agent on different questions, so rates across them are no
comparison.
"""
import argparse
import csv
import sys
from pathlib import Path

from src.eval.agent_handoffs import handoff_rows
from src.eval.agent_losses import PLACES, load_gold, load_run, place_of, write
from src.eval.agent_traces import load_titles, plan_shape, plan_step

OUTCOMES = ("right",) + PLACES
MOVES = ("won", "lost", "both", "neither")


def handoff_kind(hs):
    """none, on_path or off_path for one question's handoff rows."""
    if not hs:
        return "none"
    return "on_path" if all(h["on_path"] for h in hs) else "off_path"


def move_of(right, other):
    return {(1, 0): "won", (0, 1): "lost", (1, 1): "both", (0, 0): "neither"}[(int(right), int(other))]


def known_rows(rows, traces, gold, closed, hand, control=None):
    """rows, traces: the run; closed: {id: closed-book qa row}; hand: {id:
    [handoff rows]}; control: {id: qa row} or None."""
    out = []
    for i, r in rows.items():
        t = traces[i]
        right = bool(float(r["em"]))
        row = {"id": i, "qtype": r["qtype"], "answer_type": closed[i]["answer_type"],
               "shape": plan_shape(plan_step(t)["plan"]),
               "outcome": "right" if right else place_of(t, *gold[i]),
               "complete": int(float(r["retrieval_correct"])),
               "closed": int(float(closed[i]["em"])), "handoff": handoff_kind(hand.get(i, []))}
        row["cell"] = int(right and not row["complete"])
        if control is not None:
            row["move"] = move_of(right, bool(float(control[i]["em"])))
        out.append(row)
    return out


def groups_of(row):
    return ("all", f"qtype={row['qtype']}", f"shape={row['shape']}", f"handoff={row['handoff']}")


def _cols(sel):
    n = len(sel)
    c = sum(r["closed"] for r in sel)
    return {"n": n, "closed": c, "closed_rate": round(c / n, 4) if n else ""}


def known_table(named):
    """named: [(run name, known rows)] -> rows by group, answers and outcome."""
    out = []
    for name, rs in named:
        keys = []
        for r in rs:
            keys += [g for g in groups_of(r) if g not in keys]
        for g in keys:
            for ans in ("all", "span"):
                pool = [r for r in rs if g in groups_of(r) and ans in ("all", r["answer_type"])]
                if not pool:
                    continue
                for o in OUTCOMES + ("cell", "right_complete", "all"):
                    if o == "cell":
                        sel = [r for r in pool if r["cell"]]
                    elif o == "right_complete":
                        sel = [r for r in pool if r["outcome"] == "right" and r["complete"]]
                    else:
                        sel = [r for r in pool if o in ("all", r["outcome"])]
                    if sel:
                        out.append({"run": name, "group": g, "answers": ans, "outcome": o, **_cols(sel)})
    return out


def moves_table(rs):
    out = []
    for ans in ("all", "span"):
        for m in MOVES:
            sel = [r for r in rs if r["move"] == m and ans in ("all", r["answer_type"])]
            out.append({"answers": ans, "move": m, **_cols(sel)})
    return out


def _by_id(hs):
    by = {}
    for h in hs:
        by.setdefault(h["id"], []).append(h)
    return by


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--control")
    ap.add_argument("--closed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", nargs="+", default=["data/processed/hotpotqa_dev.jsonl"])
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    rows, traces = load_run(args.results, args.run)
    closed, _ = load_run(args.results, args.closed)
    missing = set(rows) - set(closed)
    assert not missing, f"{len(missing)} questions of the run have no closed-book row"
    gold = load_gold(args.data, rows)
    titles = load_titles(args.data, rows)
    hand = _by_id(handoff_rows(rows, traces, gold, titles))
    base_rows = None
    named = []
    if args.control:
        base_rows, base_traces = load_run(args.results, args.control)
        assert set(rows) == set(base_rows), "the two runs must hold the same questions"
    run_k = known_rows(rows, traces, gold, closed, hand, base_rows)
    named.append(("run", run_k))
    if args.control:
        base_hand = _by_id(handoff_rows(base_rows, base_traces, gold, titles))
        named.append(("control", known_rows(base_rows, base_traces, gold, closed, base_hand, rows)))
    out = Path(args.results) / args.out
    known = known_table(named)
    write(f"{out}_rows.csv", run_k)
    write(f"{out}_known.csv", known)
    w = csv.DictWriter(sys.stdout, fieldnames=list(known[0]))
    w.writeheader()
    w.writerows(r for r in known if r["group"] == "all" or r["group"].startswith("handoff="))
    if args.control:
        moves = moves_table(run_k)
        write(f"{out}_moves.csv", moves)
        w = csv.DictWriter(sys.stdout, fieldnames=list(moves[0]))
        w.writeheader()
        w.writerows(moves)


if __name__ == "__main__":
    main()
