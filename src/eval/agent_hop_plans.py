"""The plan's shape against MuSiQue's gold decomposition, by question type,
read from one run's traces with no model (docs/plan.md, Stage 6b, From the
traces).

    python -m src.eval.agent_hop_plans \
        --run orchestrator_guard_wide_unsup_keepans_thin_musique_explore \
        --base hybrid_ircot_guard_titles_unsup_musique_explore \
        --data-file data/processed/musique_dev.jsonl --out agent_hop_plans_musique_explore

MuSiQue writes each question's hops as sub-questions that point at earlier
answers with #k, so every question has a gold graph: 2hop and 3hop1 and
4hop1 are chains, 3hop2 joins two first hops in the third, 4hop2 joins two
first hops and asks one more, 4hop3 is a chain of two beside a single hop,
both joined in the fourth. The planner writes its lookups the same way, so
the plan has a graph too (agent_traces.refs; a #k that points forward or past
the plan is dropped). 25 Nov (agent_plans) read the plan's shape on hotpot,
where every question has two hops; 13 Dec (agent_hops, _plan.csv) read the
number of lookups against the number of hops. Here the two graphs are set
side by side. Gold is read only to score.

REL, the plan against the gold, the first that holds:

  same      as many lookups as hops and the same graph (up to the order of
            the lookups: a 3hop2 plan may ask the two first hops either way)
  same_n    as many lookups as hops and another graph (a chain written as
            parallel lookups, or a join written as a chain)
  short     fewer lookups than hops (one lookup that merges two hops, or a
            plan that stops before the last)
  long      more lookups than hops

and, beside it, the plan's depth (the longest #k path, in lookups) against
the gold's (2hop 2, 3hop1 3, 3hop2 2, 4hop1 4, 4hop2 3, 4hop3 3): shallower,
level or deeper.

Writes:

  results/<out>_rows.csv   one row per question: qtype, hops, lookups, the
                           two graphs as text, REL, the two depths, EM, the
                           base run's EM, FRONT of agent_hops
  results/<out>_type.csv   qtype by REL: n, EM of the run and the base on the
                           same ids, their paired difference with its
                           bootstrap interval, won / lost and the exact
                           McNemar p (uncorrected), the share of FRONT
                           reached_all and stopped, the mean furthest hop
                           reached over the number of hops
  results/<out>_depth.csv  qtype by plan depth against gold depth: n, EM,
                           base EM

The planner chose the plan, so a group is a set of questions it planned that
way and not a treatment; the base run's EM on the same ids is beside every
group so that a group of harder questions shows as one. A same graph is no
proof the lookups ask the gold's sub-questions; it says only that they point
at each other the same way.
"""
import argparse
import json
import re
from itertools import permutations
from pathlib import Path

from src.eval.agent_hops import walk
from src.eval.agent_losses import load_run, write
from src.eval.agent_traces import plan_step, refs
from src.eval.stats import mcnemar, paired_bootstrap

_REF = re.compile(r"#(\d+)")
REL = ("same", "same_n", "short", "long")
DEPTH = ("shallower", "level", "deeper")


def gold_graph(sub_questions):
    """((parents of hop 1), (parents of hop 2), ...), 0-based, from the gold
    sub-questions' #k."""
    return tuple(tuple(sorted({int(k) - 1 for k in _REF.findall(q)} & set(range(j))))
                 for j, q in enumerate(sub_questions))


def plan_graph(plan):
    """The same for the planned lookups; a #k that points at itself, forward
    or past the plan is dropped."""
    return tuple(tuple(sorted(refs(p) & set(range(j)))) for j, p in enumerate(plan))


def depth(g):
    """The longest path in nodes (a lone lookup is 1, an empty plan 0)."""
    d = []
    for ps in g:
        d.append(1 + max((d[p] for p in ps), default=0))
    return max(d, default=0)


def same_graph(a, b):
    """The two graphs are the same up to renumbering their nodes."""
    if len(a) != len(b):
        return False
    ea = {(p, j) for j, ps in enumerate(a) for p in ps}
    eb = {(p, j) for j, ps in enumerate(b) for p in ps}
    if len(ea) != len(eb):
        return False
    return any({(m[p], m[j]) for p, j in ea} == eb for m in permutations(range(len(a))))


def relation(plan_g, gold_g):
    if len(plan_g) < len(gold_g):
        return "short"
    if len(plan_g) > len(gold_g):
        return "long"
    return "same" if same_graph(plan_g, gold_g) else "same_n"


def depth_rel(plan_g, gold_g):
    a, b = depth(plan_g), depth(gold_g)
    return "shallower" if a < b else "level" if a == b else "deeper"


def show(g):
    """(), (0,) -> '-|1': each node's parents, 1-based, '-' for none."""
    return "|".join(",".join(str(p + 1) for p in ps) or "-" for ps in g)


def load_gold(data_file, ids):
    """{id: (gold answers, [(hop answer, gold chunk id)], [sub-questions])}."""
    want, out = set(ids), {}
    with open(data_file) as f:
        for line in f:
            d = json.loads(line)
            if d["id"] in want:
                golds = [d["answer"]] + [a for a in d.get("answer_aliases", []) if a]
                rp = d["reasoning_path"]
                out[d["id"]] = (golds, [(h["answer"], h["gold_chunk_id"]) for h in rp],
                                [h["sub_question"] for h in rp])
    return out


def qtype_of(qid, row=None):
    return (row or {}).get("qtype") or qid.split("__", 1)[0]


def facts(rows, traces, gold, base_rows=None):
    out = []
    for i in rows:
        golds, path, subs = gold[i]
        pg, gg = plan_graph(plan_step(traces[i])["plan"]), gold_graph(subs)
        R, front, _ = walk(traces[i], golds, path)
        r = {"id": i, "qtype": qtype_of(i, rows[i]), "hops": len(path), "lookups": len(pg),
             "gold_graph": show(gg), "plan_graph": show(pg), "rel": relation(pg, gg),
             "gold_depth": depth(gg), "plan_depth": depth(pg), "depth": depth_rel(pg, gg),
             "em": int(float(rows[i]["em"]) == 1.0), "front": front, "reached": R}
        if base_rows is not None:
            r["base_em"] = int(float(base_rows[i]["em"]) == 1.0)
        out.append(r)
    return out


def _cell(qs, key, val, base):
    row = {key: val, "n": len(qs)}
    if not qs:
        return row
    row["em"] = round(sum(r["em"] for r in qs) / len(qs), 4)
    if base:
        row["base_em"] = round(sum(r["base_em"] for r in qs) / len(qs), 4)
        a, b = [r["base_em"] for r in qs], [r["em"] for r in qs]
        d, lo, hi = paired_bootstrap(a, b)
        lost, won, p = mcnemar(a, b)
        row.update(diff=round(d, 4), lo=round(lo, 4), hi=round(hi, 4), won=won, lost=lost,
                   p=round(p, 4))
    return row


def tables(f):
    base = bool(f) and "base_em" in f[0]
    types = sorted({r["qtype"] for r in f}) + ["all"]
    by_type, by_depth = [], []
    for t in types:
        qs = [r for r in f if t == "all" or r["qtype"] == t]
        for rel in REL + ("all",):
            g = [r for r in qs if rel == "all" or r["rel"] == rel]
            row = dict(qtype=t, **_cell(g, "rel", rel, base))
            if g:
                row["share"] = round(len(g) / len(qs), 4)
                row["reached_all"] = round(sum(r["front"] == "reached_all" for r in g) / len(g), 4)
                row["stopped"] = round(sum(r["front"] == "stopped" for r in g) / len(g), 4)
                row["reached_frac"] = round(sum(r["reached"] / r["hops"] for r in g) / len(g), 4)
            by_type.append(row)
        for d in DEPTH + ("all",):
            g = [r for r in qs if d == "all" or r["depth"] == d]
            by_depth.append(dict(qtype=t, **_cell(g, "depth", d, base)))
    return by_type, by_depth


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", default=None, help="a run on the same ids whose EM is set beside")
    ap.add_argument("--data-file", default="data/processed/musique_dev.jsonl")
    ap.add_argument("--results", dest="results_dir", default="results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows, traces = load_run(a.results_dir, a.run)
    base_rows = load_run(a.results_dir, a.base)[0] if a.base else None
    if base_rows is not None:
        assert set(base_rows) == set(rows), "the base run has other ids"
    gold = load_gold(a.data_file, rows)
    assert set(gold) == set(rows), "ids missing from the data file"
    f = facts(rows, traces, gold, base_rows)
    by_type, by_depth = tables(f)
    out = Path(a.results_dir)
    write(out / f"{a.out}_rows.csv", f)
    write(out / f"{a.out}_type.csv", by_type)
    write(out / f"{a.out}_depth.csv", by_depth)
    for r in by_type:
        if r["rel"] == "all" or r["qtype"] == "all":
            print(r)


if __name__ == "__main__":
    main()
