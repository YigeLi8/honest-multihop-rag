"""How far the main agent's lookups got along MuSiQue's gold decomposition,
read from one run's traces with no model (docs/plan.md, Stage 6b, From the
traces).

    python -m src.eval.agent_hops \
        --run orchestrator_guard_wide_unsup_keepans_thin_musique_explore \
        --base hybrid_ircot_guard_titles_unsup_musique_explore \
        --data-file data/processed/musique_dev.jsonl --out agent_hops_musique_explore

MuSiQue gives each question its hops in order (reasoning_path): a
sub-question, its answer and the one paragraph holding it. agent_traces and
agent_drops place a wrong answer by where the final string was; here every
hop's answer is looked for in the lookups' answers, so a chain can be followed
to the hop where it stopped. Gold is read only to score.

A hop is reached when some lookup's answer matches its answer (reached_by:
normalized, the gold string inside the answer, "Toronto, Ontario" for
"Toronto"; not the other way round, which takes "2012" for "Sales began
worldwide in April 2012" and "two" for "two alliances"; an answer that is not one, agent_traces.is_non_answer, matches
nothing). One lookup can reach two hops ("In which city was the performer of
Darlings formed?" answers hops 1 and 2 with "Toronto"), so the furthest hop
reached, R, is read and not the first hop missed. The hop after it, F = R + 1,
is the frontier, and FRONT says what stopped there, the first that holds:

  reached_all  every hop up to the last was reached by some lookup (R = the
               number of hops): the chain got there, the final read did not
  stopped      R > 0 and the lookup that reached hop R was the last one: the
               plan ran out with an intermediate answer (the "execution gap"
               of HopAlign, 2612.16573, paper log 11 Dec, seen from the plan)
  not_retrieved  the frontier's gold paragraph was never retrieved
  not_kept     retrieved, and no keep step kept it
  kept         kept in the notebook, and no lookup answered with its answer

Writes:

  results/<out>_rows.csv     one row per question: hops, lookups, plan shape,
                             R, FRONT, the place of agent_losses, EM (no text)
  results/<out>_front.csv    the wrong answers by FRONT and number of hops, the
                             right ones beside them
  results/<out>_plan.csv     number of hops by number of lookups: n, EM, the
                             mean R and the share stopped
  results/<out>_frontier.csv  the wrong answers that stopped short of the
                             last hop, by FRONT: what the frontier lookup
                             answered (frontier, below), which lookup was
                             shown the frontier hop's paragraph, how often
                             its answer was pasted into a later lookup, and
                             how many were one-lookup plans
  results/<out>_bridge.csv   by hops, the wrong replies that hold an
                             intermediate hop's answer and no gold form, for
                             the run and the base (pred_bridge; the right
                             entity of the wrong hop, "Bobby Brown" for the
                             character he plays)
  results/<out>_by_hop.csv   each hop position by number of hops: the share of
                             questions whose hop paragraph the agent retrieved,
                             kept and answered, and (with --base) the share the
                             base run retrieved

The match is a string test: an answer in another or shorter form ("U.S."
for "United States", "Stallman" for "Richard Stallman") is a miss and a
long answer holding the gold by chance a hit, so R is approximate both
ways, and more often low than high. MuSiQue's 3hop2, 4hop2 and 4hop3 questions are not
a single chain (two hops can both feed a later one), and their hop order is
the dataset's.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.eval.agent_losses import load_run, place_of, write
from src.eval.agent_traces import is_non_answer, lookups, plan_shape, plan_step
from src.eval.answer_metrics import normalize

FRONT = ("reached_all", "stopped", "not_retrieved", "not_kept", "kept")


def load_paths(data_file, ids):
    """{id: (question, gold answers, [(hop answer, gold chunk id), ...])}."""
    want, out = set(ids), {}
    with open(data_file) as f:
        for line in f:
            d = json.loads(line)
            if d["id"] in want:
                golds = [d["answer"]] + [a for a in d.get("answer_aliases", []) if a]
                path = [(h["answer"], h["gold_chunk_id"]) for h in d["reasoning_path"]]
                out[d["id"]] = (d["question"], golds, path,
                                {c["chunk_id"]: c["text"] for c in d["chunks"]})
    return out


def _inside(a, b):
    a, b = normalize(a), normalize(b)
    return bool(a) and f" {a} " in f" {b} "


def reached_by(trace, answers):
    """Index (0-based) of the first lookup whose answer matches one of the hop's
    answers, or None."""
    for k, s in enumerate(lookups(trace)):
        a = s.get("sub_answer") or ""
        if is_non_answer(a, s.get("sub_question") or s.get("planned") or ""):
            continue
        if any(_inside(g, a) for g in answers):
            return k
    return None


def hop_state(trace, chunk_id):
    """(retrieved by some search, kept in the notebook or by a keep step)."""
    got = any(chunk_id in h["retrieved"] for h in trace.get("hops", []))
    kept = chunk_id in (trace.get("notebook") or []) or any(
        chunk_id in (s.get("kept") or []) for s in trace.get("steps", []))
    return got, kept


def walk(trace, golds, path):
    """(R, FRONT, [lookup index reaching hop j or None for each hop]). The last
    hop is matched against every gold form."""
    by = [reached_by(trace, golds if j == len(path) - 1 else [a])
          for j, (a, _) in enumerate(path)]
    R = max((j + 1 for j, k in enumerate(by) if k is not None), default=0)
    if R == len(path):
        return R, "reached_all", by
    if R > 0 and by[R - 1] == len(lookups(trace)) - 1:
        return R, "stopped", by
    got, kept = hop_state(trace, path[R][1])
    return R, ("kept" if kept else "not_kept" if got else "not_retrieved"), by


def pred_bridge(pred, golds, path):
    """A wrong reply that holds an intermediate hop's answer (and no gold
    form): the final read answered with an entity of the way there."""
    if any(_inside(g, pred) for g in golds):
        return False
    return any(_inside(a, pred) for a, _ in path[:-1])


def bridge_rows(runs, paths):
    """For each (name, {id: qa row}): by hops, the wrong replies and how many
    of them hold an intermediate hop's answer."""
    out = []
    for name, rows in runs:
        for h in sorted({len(paths[i][2]) for i in rows}) + ["all"]:
            ids = [i for i in rows if h == "all" or len(paths[i][2]) == h]
            wrong = [i for i in ids if float(rows[i]["em"]) != 1.0]
            out.append({"run": name, "hops": h, "n": len(ids), "wrong": len(wrong),
                        "pred_bridge": sum(pred_bridge(rows[i]["answer_pred"], paths[i][1],
                                                       paths[i][2]) for i in wrong)})
    return out


def shown_to(trace, chunk_id):
    """The lookups (0-based) whose keep steps were shown the paragraph."""
    return {int(s["sub"]) for s in trace.get("steps", [])
            if s.get("role") == "subagent" and "shown" in s and chunk_id in s["shown"]}


def frontier(trace, path, R, by):
    """What the lookup at the frontier did, for a chain that did not reach the
    last hop: the lookup after the one that reached hop R (the first lookup
    when R = 0). (its index or None, ANSWER, SHOWN, pasted) where ANSWER is
    none (no such lookup), non_answer or other; SHOWN whether the frontier
    hop's paragraph was shown to that lookup, only to another, or to none; and
    pasted whether its answer filled a later lookup's #k."""
    subs = lookups(trace)
    k = 0 if R == 0 else by[R - 1] + 1
    seen = shown_to(trace, path[R][1])
    shown = "frontier" if k in seen else "other" if seen else "not_shown"
    if k >= len(subs):
        return None, "none", shown, False
    s = subs[k]
    ans = "non_answer" if is_non_answer(s.get("sub_answer") or "", s.get("sub_question") or "") \
        else "other"
    later = [t.get("planned") or "" for t in subs[k + 1:]]
    return k, ans, shown, any(f"#{k + 1}" in t for t in later)


def facts(rows, traces, paths):
    out = {}
    for i in rows:
        q, golds, path, texts = paths[i]
        R, front, by = walk(traces[i], golds, path)
        out[i] = {"id": i, "hops": len(path), "qtype": rows[i].get("qtype", ""),
                  "lookups": len(lookups(traces[i])),
                  "shape": plan_shape(plan_step(traces[i])["plan"]),
                  "reached": R, "front": front,
                  "place": place_of(traces[i], golds, texts),
                  "em": int(float(rows[i]["em"]) == 1.0),
                  "pred_bridge": int(pred_bridge(rows[i]["answer_pred"], golds, path))}
        if front != "reached_all":
            k, ans, shown, pasted = frontier(traces[i], path, R, by)
            out[i].update(front_lookup="" if k is None else k + 1, front_answer=ans,
                          front_shown=shown, front_pasted=int(pasted))
    return out


def tables(f, base_traces=None, paths=None):
    """(front, plan, by_hop) rows from facts (and the base run's traces)."""
    groups = sorted({r["hops"] for r in f.values()})
    front = []
    for h in groups + ["all"]:
        qs = [r for r in f.values() if h == "all" or r["hops"] == h]
        wrong = [r for r in qs if not r["em"]]
        row = {"hops": h, "n": len(qs), "right": len(qs) - len(wrong), "wrong": len(wrong)}
        row.update({k: sum(r["front"] == k for r in wrong) for k in FRONT})
        row.update({f"right_{k}": sum(r["front"] == k for r in qs if r["em"]) for k in FRONT})
        row.update({f"bridge_{k}": sum(r["front"] == k and r["pred_bridge"] for r in wrong)
                    for k in FRONT})
        front.append(row)

    plan = []
    for h in groups + ["all"]:
        for n in sorted({r["lookups"] for r in f.values()}) + ["all"]:
            qs = [r for r in f.values() if (h == "all" or r["hops"] == h)
                  and (n == "all" or r["lookups"] == n)]
            if qs:
                plan.append({"hops": h, "lookups": n, "n": len(qs),
                             "em": sum(r["em"] for r in qs) / len(qs),
                             "mean_reached": sum(r["reached"] for r in qs) / len(qs),
                             "reached_all": sum(r["front"] == "reached_all" for r in qs) / len(qs),
                             "stopped": sum(r["front"] == "stopped" for r in qs) / len(qs)})

    lead = []
    wrong = [r for r in f.values() if not r["em"] and r["front"] != "reached_all"]
    for k in FRONT[1:] + ("all",):
        qs = [r for r in wrong if k == "all" or r["front"] == k]
        row = {"front": k, "wrong": len(qs)}
        for col, vals in (("front_answer", ("none", "non_answer", "other")),
                          ("front_shown", ("frontier", "other", "not_shown"))):
            row.update({f"{col.split('_')[1]}_{v}": sum(r[col] == v for r in qs) for v in vals})
        row["pasted"] = sum(r["front_pasted"] for r in qs)
        row["one_lookup"] = sum(r["lookups"] == 1 for r in qs)
        lead.append(row)

    by_hop = []
    if paths is not None:
        for h in groups:
            ids = [i for i, r in f.items() if r["hops"] == h]
            for j in range(h):
                row = {"hops": h, "hop": j + 1, "n": len(ids)}
                cid = {i: paths[i][2][j][1] for i in ids}
                st = {i: hop_state(f[i]["_trace"], cid[i]) for i in ids}
                row["retrieved"] = sum(g for g, _ in st.values()) / len(ids)
                row["kept"] = sum(k for _, k in st.values()) / len(ids)
                row["answered"] = sum(f[i]["_by"][j] is not None for i in ids) / len(ids)
                if base_traces is not None:
                    row["base_retrieved"] = sum(hop_state(base_traces[i], cid[i])[0]
                                                for i in ids) / len(ids)
                by_hop.append(row)
    return front, plan, lead, by_hop


def run(rows, traces, paths, base_traces=None):
    f = facts(rows, traces, paths)
    for i in f:
        q, golds, path, _ = paths[i]
        f[i]["_trace"], f[i]["_by"] = traces[i], walk(traces[i], golds, path)[2]
    front, plan, lead, by_hop = tables(f, base_traces, paths)
    rows_out = [{k: v for k, v in r.items() if not k.startswith("_")} for r in f.values()]
    return rows_out, front, plan, lead, by_hop


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", default=None, help="a run on the same ids whose retrieval is set beside")
    ap.add_argument("--data-file", default="data/processed/musique_dev.jsonl")
    ap.add_argument("--results", dest="results_dir", default="results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows, traces = load_run(a.results_dir, a.run)
    base_rows, base = load_run(a.results_dir, a.base) if a.base else (None, None)
    if base is not None:
        assert set(base) == set(rows), "the base run has other ids"
    paths = load_paths(a.data_file, rows)
    assert set(paths) == set(rows), "ids missing from the data file"
    out = Path(a.results_dir)
    rows_out, front, plan, lead, by_hop = run(rows, traces, paths, base)
    write(out / f"{a.out}_rows.csv", rows_out)
    write(out / f"{a.out}_front.csv", front)
    write(out / f"{a.out}_plan.csv", plan)
    write(out / f"{a.out}_frontier.csv", lead)
    write(out / f"{a.out}_bridge.csv", bridge_rows(
        [(a.run, rows)] + ([(a.base, base_rows)] if a.base else []), paths))
    write(out / f"{a.out}_by_hop.csv", by_hop)
    for r in front:
        print(r)


if __name__ == "__main__":
    main()
