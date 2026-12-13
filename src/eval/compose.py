"""One change read out of a run that carries several, and a control made whole
from a run on the questions the changes can touch (docs/plan.md, Stage 6b,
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

    python -m src.eval.compose --touched RUN --check 50 --out IDS.txt
    python -m src.eval.compose --fill PART --from RUN --out NAME

The control, the same system with the flags off, repeats the run on every
question no flag can act on, so it has to run only on the touched ones: for
the agent a plan of one lookup, or a longer one when the question reads as a
comparison; for ircot, which has the compare read only, a question that reads
as one. --touched writes their ids for run_qa --ids, in the run's order, and
with them --check of the others (50 when not given), drawn with
random.Random(5) from the others in the run's order.

--fill takes PART, the control's run on those ids, and writes the whole
control as a run: PART where it has the question, RUN elsewhere (its seconds
too, so a filled run's latency is a mix of the two), in RUN's order. It stops
when PART has a question RUN has not or lacks a touched one, and when an
untouched one that is in both has other raw outputs, another answer or
another number of calls: then untouched does not mean identical. It also
stops when a touched question has another plan in PART, since under another
cap on the lookups the untouched ones are nearly all the same, and when PART
repeats RUN on every touched question, as it does with its flags left on.
"""
import argparse
import random

from src.eval.vote import read_run, write_run
from src.pipeline.multihop import compares

USAGE = """
  compose.py --base CONTROL --arm RUN --plan {one,more} --out NAME
  compose.py --touched RUN [--check N] --out IDS.txt
  compose.py --fill PART --from RUN --out NAME
each with [--results DIR]"""


def planned(trace):
    return len(trace["steps"][0]["plan"])


def touched(trace):
    """Whether pipeline.replan or pipeline.compare_read can act on this
    question, from the plan and the wording; the trace may be of a run with
    the flags or without. Not from stop_reason: a compare read that was tried
    and fell back leaves no "+compare" there, and it cost a call."""
    if "steps" in trace:                        # the agent; its first step is the plan
        return planned(trace) == 1 or compares(trace["steps"][0]["question"])
    return compares(trace["hops"][0]["query"])  # ircot; its first query is the question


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


def control_ids(run, check, seed=5):
    """The ids the control of run has to run, in run's order: every touched
    question and `check` of the others, or all of them when there are fewer.
    Returns (ids, the touched among them, how many others run has)."""
    _, rows, traces = run
    acts = [i for i in rows if touched(traces[i])]
    others = [i for i in rows if not touched(traces[i])]
    take = {*acts, *random.Random(seed).sample(others, min(check, len(others)))}
    return [i for i in rows if i in take], acts, len(others)


def fill(part, run):
    """part and run as in compose, part on some of run's questions. Returns
    (rows, traces, the touched questions, the untouched ones that are in both
    and were compared)."""
    name, rows, traces = part
    whole, all_rows, all_traces = run

    def stop(what, ids):
        if ids:
            raise SystemExit(f"{name}: {what}: {len(ids)}, e.g. {ids[0]}")

    def plan(trace):
        return trace["steps"][0]["plan"] if "steps" in trace else None

    stop(f"questions that are not in {whole}", [i for i in rows if i not in all_rows])
    acts = [i for i in all_rows if touched(all_traces[i])]
    stop(f"touched questions of {whole} missing", [i for i in acts if i not in rows])
    stop(f"touched questions with another plan than in {whole}",
         [i for i in acts if plan(traces[i]) != plan(all_traces[i])])
    both = [i for i in rows if not touched(all_traces[i])]
    for field, mine, own in (("raw_outputs", traces, all_traces), ("answer_pred", rows, all_rows),
                             ("gen_calls", rows, all_rows)):
        stop(f"untouched questions with other {field} than in {whole}",
             [i for i in both if mine[i][field] != own[i][field]])
    if acts and all(traces[i]["raw_outputs"] == all_traces[i]["raw_outputs"] for i in acts):
        raise SystemExit(f"{name}: the same as {whole} on all {len(acts)} touched questions, "
                         "so it is no control; were its flags on?")
    return ({i: rows[i] if i in rows else all_rows[i] for i in all_rows},
            {i: traces[i] if i in rows else all_traces[i] for i in all_rows}, acts, both)


def save(results_dir, out, rows, traces):
    """write_run, with the columns of both runs in every row."""
    keys = list(dict.fromkeys(k for r in rows.values() for k in r))
    write_run(results_dir, out, {i: {k: r.get(k, "") for k in keys} for i, r in rows.items()}, traces)


def parse(argv=None):
    ap = argparse.ArgumentParser(usage=USAGE)
    job = ap.add_mutually_exclusive_group(required=True)
    job.add_argument("--base", help="the control of the run in --arm")
    job.add_argument("--touched", metavar="RUN", help="write the ids RUN's control has to run")
    job.add_argument("--fill", metavar="PART", help="the control's run on those ids")
    ap.add_argument("--arm", help="with --base: the run with both flags")
    ap.add_argument("--plan", choices=("one", "more"), help="with --base: the plans to keep the arm on")
    ap.add_argument("--check", type=int, metavar="N",
                    help="with --touched: untouched questions to add (default 50)")
    ap.add_argument("--from", metavar="RUN", help="with --fill: the run with the flags")
    ap.add_argument("--out", required=True, help="a run's name; with --touched the file for the ids")
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    got = vars(args)
    for opt, lead in (("arm", "base"), ("plan", "base"), ("from", "fill"), ("check", "touched")):
        if got[opt] is not None and got[lead] is None:
            ap.error(f"--{opt} goes with --{lead}")
        if got[opt] is None and got[lead] is not None and opt != "check":
            ap.error(f"--{lead} needs --{opt}")
    if args.fill is not None and args.out in (args.fill, got["from"]):
        ap.error("--out names one of the two runs it reads")
    return args


def main(argv=None):
    args = parse(argv)
    if args.touched is not None:
        run = read_run(args.results, args.touched)
        ids, acts, others = control_ids(run, 50 if args.check is None else args.check)
        with open(args.out, "w") as f:
            f.write("\n".join(ids) + "\n")
        print(f"{args.out}: {len(ids)} of {len(run[1])} questions of {args.touched}, "
              f"{len(acts)} touched and {len(ids) - len(acts)} of the {others} others")
    elif args.fill is not None:
        part, run = (read_run(args.results, r) for r in (args.fill, vars(args)["from"]))
        rows, traces, acts, both = fill(part, run)
        save(args.results, args.out, rows, traces)
        moved = sum(rows[i]["answer_pred"] != run[1][i]["answer_pred"] for i in acts)
        print(f"{args.out}: {len(part[1])} of {len(rows)} questions from {part[0]}, "
              f"{len(rows) - len(part[1])} from {run[0]}; {len(both)} untouched ones checked"
              f"{', the same in both' if both else ''}; {moved} of the {len(acts)} touched with another answer")
    else:
        base, arm = (read_run(args.results, r) for r in (args.base, args.arm))
        rows, traces, take = compose(base, arm, args.plan)
        save(args.results, args.out, rows, traces)
        moved = sum(rows[i]["answer_pred"] != base[1][i]["answer_pred"] for i in take)
        print(f"{args.out}: {len(take)} of {len(rows)} questions from {args.arm}, {moved} with another answer")


if __name__ == "__main__":
    main()
