"""Majority vote over the answers of several runs of one pipeline on the same
questions: the baseline that spends as many model calls as a multi-hop agent
(docs/preregistration_4.md).

    python -m src.eval.vote --runs R0 R1 R2 --out NAME [--results results]

Per question the winning answer is the one (after the answer normalization)
with strictly more votes than every other; on a tie, or when all differ, the
first run's answer stands. The output row is the row of the first run that
holds the winning answer, so em, f1 and the retrieval columns belong to that
chain; the cost columns are summed over all the runs, since every run was paid
for. Writes results/NAME_qa.csv and results/NAME_trace.jsonl in the layout of
a single run, so agent_losses reads it unchanged. Gold is not read: em and f1
are the columns already in the runs, used for the printout only.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from src.eval.answer_metrics import normalize

SUMMED = ("gen_calls", "latency_s", "prompt_tokens", "reasoning_tokens")


def pick(answers):
    """Index of the chosen run among `answers` (one normalized answer per
    run): the first run holding the winning answer, or run 0 without one."""
    counts = Counter(answers)
    top = counts.most_common(2)
    if len(top) == 1 or top[0][1] > top[1][1]:
        return answers.index(top[0][0])
    return 0


def vote(runs):
    """runs: list of (name, rows, traces), rows and traces keyed by id. Returns
    (rows, traces) of the voted run, in the first run's order."""
    ids = list(runs[0][1])
    for name, rows, _ in runs[1:]:
        assert set(rows) == set(ids), (
            f"{name} does not hold the same ids as {runs[0][0]}: "
            f"{len(set(rows) ^ set(ids))} differ")
    for j, (name, _, traces) in enumerate(runs):
        for other, _, others in runs[:j]:      # the same seed twice outvotes everything
            assert len(ids) < 2 or any(traces[i].get("raw_outputs") != others[i].get("raw_outputs")
                                       or "raw_outputs" not in traces[i] for i in ids), (
                f"{name} and {other} are the same run")
    out_rows, out_traces = {}, {}
    for i in ids:
        answers = [normalize(rows[i]["answer_pred"]) for _, rows, _ in runs]
        k = pick(answers)
        name, rows, traces = runs[k]
        row = dict(rows[i])
        for col in SUMMED:
            if col in row:
                total = sum(float(r[i][col]) for _, r, _ in runs)
                row[col] = int(total) if col != "latency_s" else round(total, 3)
        row["votes"] = answers.count(answers[k])
        row["n_answers"] = len(set(answers))
        row["from_run"] = name
        out_rows[i] = row
        out_traces[i] = traces[i]
    return out_rows, out_traces


def read_run(results_dir, name):
    with open(Path(results_dir) / f"{name}_qa.csv") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    with open(Path(results_dir) / f"{name}_trace.jsonl") as f:
        traces = {d["id"]: d for d in map(json.loads, f)}
    return name, rows, traces


def write_run(results_dir, out, rows, traces):
    first = next(iter(rows.values()))
    with open(Path(results_dir) / f"{out}_qa.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(first))
        w.writeheader()
        w.writerows(rows.values())
    with open(Path(results_dir) / f"{out}_trace.jsonl", "w") as f:
        for i in rows:
            f.write(json.dumps(traces[i]) + "\n")


def summary(runs, rows):
    """EM of the vote, how often all runs agree, and how often the vote moved
    run 0's answer (and whether that was right to wrong or wrong to right)."""
    first = runs[0][1]
    n = len(rows)
    em = lambda r: float(r["em"])
    agree = sum(r["n_answers"] == 1 for r in rows.values())
    changed = [i for i in rows if rows[i]["from_run"] != runs[0][0]
               and normalize(rows[i]["answer_pred"]) != normalize(first[i]["answer_pred"])]
    to_wrong = sum(em(first[i]) == 1 and em(rows[i]) == 0 for i in changed)
    to_right = sum(em(first[i]) == 0 and em(rows[i]) == 1 for i in changed)
    return {"n": n, "em": sum(map(em, rows.values())) / n, "all_agree": agree / n,
            "changed": len(changed), "right_to_wrong": to_wrong,
            "wrong_to_right": to_right}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    runs = [read_run(args.results, r) for r in args.runs]
    rows, traces = vote(runs)
    write_run(args.results, args.out, rows, traces)
    s = summary(runs, rows)
    print(f"{args.out}: n={s['n']} EM={s['em']:.4f} all runs agree on {s['all_agree']:.1%}")
    print(f"vote changed run 0's answer on {s['changed']} ({s['changed'] / s['n']:.1%}): "
          f"right->wrong {s['right_to_wrong']}, wrong->right {s['wrong_to_right']}")


if __name__ == "__main__":
    main()
