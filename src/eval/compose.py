"""One change read out of a run that carries several (docs/plan.md, Stage 6b,
round 6).

    python -m src.eval.compose --base CONTROL --arm RUN --plan one --out NAME

Runs repeat exactly, and pipeline.replan touches only one-lookup plans while
pipeline.compare_read touches only plans of two lookups or more. So a run
with both flags, with the control put back on the questions the other flag
touches, is what a run with one flag alone gives: --plan one keeps the arm
on the one-lookup plans, --plan more on the rest. Writes results/NAME_qa.csv
and results/NAME_trace.jsonl as a run would, and prints how many questions
came from the arm and how many of those differ from the control.

The plan is the one the planner first wrote, the same in both runs (checked).
"""
import argparse

from src.eval.vote import read_run, write_run


def planned(trace):
    return len(trace["steps"][0]["plan"])


def compose(base, arm, plan):
    """base and arm: (name, rows, traces). Returns (rows, traces, ids taken
    from the arm)."""
    _, rows, traces = base
    _, arm_rows, arm_traces = arm
    assert set(rows) == set(arm_rows), "the two runs are not on the same questions"
    for i in rows:
        assert traces[i]["steps"][0]["plan"] == arm_traces[i]["steps"][0]["plan"], (
            f"{i}: the plans differ")
    take = {i for i in rows if (planned(traces[i]) == 1) == (plan == "one")}
    return ({i: arm_rows[i] if i in take else rows[i] for i in rows},
            {i: arm_traces[i] if i in take else traces[i] for i in rows}, take)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--plan", choices=("one", "more"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    base, arm = (read_run(args.results, r) for r in (args.base, args.arm))
    rows, traces, take = compose(base, arm, args.plan)
    keys = list(dict.fromkeys(k for r in rows.values() for k in r))
    write_run(args.results, args.out, {i: {k: r.get(k, "") for k in keys} for i, r in rows.items()}, traces)
    moved = sum(rows[i]["answer_pred"] != base[1][i]["answer_pred"] for i in take)
    print(f"{args.out}: {len(take)} of {len(rows)} questions from {args.arm}, {moved} with another answer")


if __name__ == "__main__":
    main()
