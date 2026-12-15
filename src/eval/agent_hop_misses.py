"""The answers no search retrieved, on MuSiQue, by what the searches asked,
read from one main-agent run and (optionally) a base run on the same ids,
with no model (docs/plan.md, Stage 6b, From the traces).

    python -m src.eval.agent_hop_misses \
        --run orchestrator_guard_wide_unsup_keepans_thin_musique_explore \
        --base hybrid_ircot_guard_titles_unsup_musique_explore \
        --data-file data/processed/musique_dev.jsonl --out agent_hop_misses_musique_explore

agent_misses does this for hotpot by the answer sentence and the gold titles.
On MuSiQue a chunk is a whole paragraph and every question has its hops in
order (reasoning_path), so a wrong answer that agent_losses.place_of puts at
not_retrieved is one whose last hop's paragraph (the answer's own) never came
up in any search. What that paragraph is about is the last hop's subject, and
the chain gets it from the hop before: the bridge, the answer of hop n-1. So
the question asked here is whether any search named the bridge.

A search names the bridge when its query holds the bridge string (agent_hops'
match: normalized, the bridge inside the query). For the agent the queries are
each lookup's first search (the lookup as asked, #k filled) and its second
search (the query its keep step wrote); for a base run, every query of its
loop. ASKED, the first that holds, for one never-retrieved wrong answer:

  not_in_pool     no paragraph of the pool holds the gold string: the answer
                  is written otherwise, and no search could retrieve it by
                  this test
  asked           some search named the bridge, and the answer's paragraph
                  still never came up
  stopped         a lookup's answer held the bridge (agent_hops.reached_by),
                  no search named it, and that lookup was the last: the plan
                  ran out one hop short
  reached         the bridge was reached by a lookup that was not the last,
                  and no later search named it
  pasted_wrong    the bridge was never reached, and some lookup's answer
                  filled a later lookup's #k: the chain went on from another
                  entity
  no_bridge       never reached and nothing pasted (one lookup, or lookups
                  that do not use each other's answers)

Also per question: where the bridge was first named (the first search of a
lookup, or only a second search), whether the answer paragraph's title was
named (all its words in some query; MuSiQue's titles are often the answer
itself, so this is rare and says the answer was guessed), and the last
lookup's second search: none, same words, narrower or new terms
(agent_traces.search2_kind), naming the bridge, or holding an earlier hop's
answer instead (searching the entity before the bridge again).

Writes:

  results/<out>_rows.csv    one row per never-retrieved wrong answer of the
                            run: hops, lookups, ASKED, where, title_named,
                            search2 and its tests, and with --base the base
                            run's place and whether its queries named the
                            bridge (no text)
  results/<out>_asked.csv   by number of hops: the never retrieved by ASKED,
                            where the bridge was named, the last lookup's
                            second search; beside it, for every question of
                            the run by place (right, read, dropped, never
                            retrieved), the share whose searches named the
                            bridge, for the run and the base

The bridge test is a string test: a query that names the bridge in another
form ("U.S." for "United States", "Drew" for "Kevin Drew") counts as not
naming it, so "asked" is a lower bound and the classes after it are upper
bounds. MuSiQue's 3hop2, 4hop2 and 4hop3 questions are not single chains, and
for them the hop before the last in the dataset's order is taken as the
bridge. Gold (answers, the hops and their paragraphs) is read only to place
and score.
"""
import argparse
from collections import defaultdict
from pathlib import Path

from src.eval.agent_hops import _inside, load_paths, reached_by
from src.eval.agent_losses import holds, load_run, place_of, write
from src.eval.agent_traces import lookups, search2_kind, words

ASKED = ("not_in_pool", "asked", "stopped", "reached", "pasted_wrong", "no_bridge")
WHERE = ("first_search", "second_only", "never")
SEARCH2 = ("none", "same", "narrower", "new_terms")


def agent_queries(trace):
    """[(lookup index, search number 1 or 2, query)] in trace order."""
    count, out = defaultdict(int), []
    for s in trace.get("steps", []):
        if s.get("role") == "subagent" and "shown" in s and s.get("query"):
            count[s["sub"]] += 1
            out.append((s["sub"], count[s["sub"]], s["query"]))
    return out


def base_queries(trace):
    return [h["query"] for h in trace.get("hops", []) if h.get("query")]


def names_bridge(query, bridge):
    return _inside(bridge, query)


def names_title(query, chunk_id):
    """MuSiQue's chunk ids are "p<k>::<title>" (hotpot's "<title>::<k>", for
    which agent_traces.title_of is written)."""
    t = words(chunk_id.split("::", 1)[-1].split(" (")[0])
    return bool(t) and t <= words(query)


def bridge_where(queries, bridge):
    """Where the bridge was first named among the agent's queries (WHERE)."""
    hits = [n for _, n, q in queries if names_bridge(q, bridge)]
    if not hits:
        return "never"
    return "first_search" if 1 in hits else "second_only"


def pasted(trace):
    """Some lookup's answer filled a later lookup's #k."""
    subs = lookups(trace)
    return any(f"#{k + 1}" in (t.get("planned") or "") for k in range(len(subs))
               for t in subs[k + 1:])


def asked_class(trace, golds, path, texts):
    """One of ASKED for a never-retrieved question."""
    if not any(holds(t, g) for t in texts.values() for g in golds):
        return "not_in_pool"
    bridge = path[-2][0]
    if bridge_where(agent_queries(trace), bridge) != "never":
        return "asked"
    k = reached_by(trace, [bridge])
    if k is not None:
        return "stopped" if k == len(lookups(trace)) - 1 else "reached"
    return "pasted_wrong" if pasted(trace) else "no_bridge"


def last_search2(trace, path):
    """(SEARCH2 kind, names the bridge, holds an earlier hop's answer) for the
    last lookup's second search; (None, 0, 0) with no lookup."""
    subs = lookups(trace)
    if not subs:
        return None, 0, 0
    k = len(subs) - 1
    q2 = next((q for s, n, q in agent_queries(trace) if s == k and n == 2), None)
    kind = search2_kind(subs[k].get("sub_question") or "", q2)
    if not q2:
        return kind, 0, 0
    bridge = path[-2][0]
    earlier = any(_inside(a, q2) for a, _ in path[:-2] if not _inside(bridge, a))
    return kind, int(names_bridge(q2, bridge)), int(earlier)


def named_share(traces, paths, ids, queries_of):
    """Share of the ids whose queries name the bridge."""
    if not ids:
        return ""
    return sum(any(names_bridge(q, paths[i][2][-2][0]) for q in queries_of(traces[i]))
               for i in ids) / len(ids)


def facts(rows, traces, paths, base_rows=None, base=None):
    """One dict per never-retrieved wrong answer of the run."""
    out = []
    for i, r in rows.items():
        q, golds, path, texts = paths[i]
        t = traces[i]
        if float(r["em"]) == 1.0 or place_of(t, golds, texts) != "not_retrieved":
            continue
        qs = agent_queries(t)
        kind, q2b, q2e = last_search2(t, path)
        row = {"id": i, "hops": len(path), "lookups": len(lookups(t)),
               "asked": asked_class(t, golds, path, texts),
               "where": bridge_where(qs, path[-2][0]),
               "title_named": int(any(names_title(x, path[-1][1]) for _, _, x in qs)),
               "search2": kind or "", "search2_bridge": q2b, "search2_earlier": q2e}
        if base is not None:
            row["base_place"] = "right" if float(base_rows[i]["em"]) == 1.0 else \
                place_of(base[i], golds, texts)
            row["base_named"] = int(any(names_bridge(x, path[-2][0]) for x in base_queries(base[i])))
        out.append(row)
    return out


def places(rows, traces, paths):
    """{place: [ids]} over every question: right, or where the string was."""
    by = defaultdict(list)
    for i, r in rows.items():
        golds, texts = paths[i][1], paths[i][3]
        by["right" if float(r["em"]) == 1.0 else place_of(traces[i], golds, texts)].append(i)
    return by


def asked_table(f, rows, traces, paths, base_rows=None, base=None):
    groups = sorted({len(p[2]) for p in paths.values()})
    by = places(rows, traces, paths)
    base_by = places(base_rows, base, paths) if base is not None else {}
    out = []
    for h in groups + ["all"]:
        qs = [r for r in f if h == "all" or r["hops"] == h]
        row = {"hops": h, "never": len(qs)}
        row.update({k: sum(r["asked"] == k for r in qs) for k in ASKED})
        row.update({f"where_{k}": sum(r["where"] == k for r in qs) for k in WHERE})
        row["title_named"] = sum(r["title_named"] for r in qs)
        row.update({f"s2_{k}": sum(r["search2"] == k for r in qs) for k in SEARCH2})
        row["s2_bridge"] = sum(r["search2_bridge"] for r in qs)
        row["s2_earlier"] = sum(r["search2_earlier"] for r in qs)
        if base is not None:
            row["base_never"] = sum(r["base_place"] == "not_retrieved" for r in qs)
            row["base_right"] = sum(r["base_place"] == "right" for r in qs)
            row["base_named"] = sum(r["base_named"] for r in qs)

        def keep(ids):
            return [i for i in ids if h == "all" or len(paths[i][2]) == h]
        for p in ("right", "in_context", "dropped", "not_retrieved"):
            ids = keep(by.get(p, []))
            row[f"n_{p}"] = len(ids)
            row[f"named_{p}"] = named_share(traces, paths, ids, lambda t: [x for _, _, x in agent_queries(t)])
            if base is not None:
                bids = keep(base_by.get(p, []))
                row[f"base_n_{p}"] = len(bids)
                row[f"base_named_{p}"] = named_share(base, paths, bids, base_queries)
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", default=None, help="a run on the same ids set beside")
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
    f = facts(rows, traces, paths, base_rows, base)
    table = asked_table(f, rows, traces, paths, base_rows, base)
    out = Path(a.results_dir)
    write(out / f"{a.out}_rows.csv", f)
    write(out / f"{a.out}_asked.csv", table)
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
