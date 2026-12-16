"""The answers retrieved and not kept, on MuSiQue, against the question's own
hops, read from one main-agent run and (optionally) a base run on the same
ids, with no model (docs/plan.md, Stage 6b, From the traces).

    python -m src.eval.agent_hop_drops \
        --run orchestrator_guard_wide_unsup_keepans_thin_musique_explore \
        --base hybrid_ircot_guard_titles_unsup_musique_explore \
        --data-file data/processed/musique_dev.jsonl --out agent_hop_drops_musique_explore

agent_drops does this for hotpot by the answer sentence and the gold titles.
On MuSiQue a chunk is a whole paragraph and every question has its hops in
order (reasoning_path), so a wrong answer that agent_losses.place_of puts at
dropped is one where some retrieved paragraph held the gold string and none
of them reached the final read. Per question:

HOLDER, which paragraphs held the string (the first that holds): the last
hop's own paragraph (answer_para), only an earlier hop's (hop_para), only
paragraphs off the gold path that mention it (other_para).

SHOWN, which lookup's keep steps were shown a holder: the last lookup, only an
earlier one, none (retrieved outside a lookup). The same for the answer's own
paragraph alone, with not_retrieved when it never came up.

The deciding lookup is the last one shown a holder (agent_drops.deciding). For
it: ASKED, whether the lookup as asked (#k filled) names the bridge, the
answer of the hop before the last (bridge_named: it asked the last hop of the
right entity), was filled by #k without naming it (pasted_other), or neither
(unfilled); bridge_part, the bridge named in a shorter form (a word of it, not all);
ANSWER, what it came back with (non_answer, gold, an intermediate
hop's answer, other); KEPT, other paragraphs or nothing; FROM, where its
answer's string was (agent_drops.answer_from); the holder's best position in
a list it was shown; and whether the final reply repeats its answer.

Also: the reply holds a gold form (a longer reply EM rejects), and every gold
form is longer than four words (a clause MuSiQue takes as the answer span).

BREAK, the first thing that broke the chain, in this order: the plan's reply
cut to fewer lookups (cut); a non-answer pasted into a later lookup
(non_answer); a pasted answer holding no hop's answer (pasted_wrong); the last
lookup answering with a non-answer (last_non_answer); the plan ran out on an
intermediate answer (stopped, agent_hops.walk); lookups that never use each
other (no_chain); none of these (intact). agent_hops' FRONT and R are written
beside it.

Writes:

  results/<out>_rows.csv   one row per dropped wrong answer of the run: hops,
                           lookups, plan shape, HOLDER, SHOWN, the answer
                           paragraph's SHOWN, the deciding lookup and its
                           ASKED, bridge_part, ANSWER, KEPT, FROM, position,
                           repeat, reply_gold, long_gold,
                           BREAK, R, FRONT and with --base the base run's
                           place (no text)
  results/<out>_by.csv     the same counted by number of hops
  results/<out>_keep.csv   over every question: the first lookup that names
                           the bridge and is shown the answer's paragraph,
                           whether its keep steps kept it, by the question's
                           outcome and the paragraph's best position shown

The tests are string tests as in agent_hops: a bridge or answer in another
form counts as not named, so bridge_named is a lower bound; a paragraph that
mentions the gold string in passing counts as a holder. MuSiQue's 3hop2,
4hop2 and 4hop3 questions are not single chains, and for them the hop before
the last in the dataset's order is taken as the bridge. Gold (answers, the
hops and their paragraphs) is read only to place and score.
"""
import argparse
from pathlib import Path

from src.eval.agent_drops import FROM, answer_from, deciding, keep_steps
from src.eval.agent_hops import _inside, load_paths, walk
from src.eval.agent_losses import load_run, place_of, write
from src.eval.agent_traces import (holders, is_non_answer, lookups, plan_cut, plan_shape, plan_step, refs,
                                   shown_to, words)
from src.eval.answer_metrics import normalize

HOLDER = ("answer_para", "hop_para", "other_para")
SHOWN = ("last", "earlier", "none")
ASKED = ("bridge_named", "pasted_other", "unfilled")
ANSWER = ("non_answer", "gold", "hop_answer", "other")
KEPT = ("other", "nothing")
BREAK = ("cut", "non_answer", "pasted_wrong", "last_non_answer", "stopped", "no_chain", "intact")
POS = (("1", 1, 1), ("2-3", 2, 3), ("4+", 4, 99))


def holder_role(ids, path):
    """One of HOLDER for a set of holder chunk ids."""
    if path[-1][1] in ids:
        return "answer_para"
    return "hop_para" if any(c in ids for _, c in path[:-1]) else "other_para"


def shown_where(trace, ids):
    """One of SHOWN: the latest lookup whose keep steps were shown one of ids."""
    who = shown_to(trace, set(ids))
    if not who:
        return "none"
    return "last" if max(who) == len(lookups(trace)) - 1 else "earlier"


def asked_kind(sub, path):
    """One of ASKED for a lookup step."""
    if _inside(path[-2][0], sub.get("sub_question") or ""):
        return "bridge_named"
    return "pasted_other" if refs(sub.get("planned") or "") else "unfilled"


def answer_kind(sub, golds, path):
    """One of ANSWER for a lookup step."""
    a = sub.get("sub_answer") or ""
    if is_non_answer(a, sub.get("sub_question") or ""):
        return "non_answer"
    if any(_inside(g, a) for g in golds):
        return "gold"
    return "hop_answer" if any(_inside(h, a) for h, _ in path[:-1]) else "other"


def chain_break(trace, golds, path):
    """(one of BREAK, R, FRONT)."""
    R, front, _ = walk(trace, golds, path)
    if plan_cut(trace):
        return "cut", R, front
    subs = lookups(trace)
    answers = [h for h, _ in path[:-1]] + list(golds)
    for k, s in enumerate(subs):
        if not any(k in refs(t.get("planned") or "") for t in subs[k + 1:]):
            continue
        if is_non_answer(s["sub_answer"], s.get("sub_question") or ""):
            return "non_answer", R, front
        if not any(_inside(h, s["sub_answer"]) for h in answers):
            return "pasted_wrong", R, front
    if subs and is_non_answer(subs[-1]["sub_answer"], subs[-1].get("sub_question") or ""):
        return "last_non_answer", R, front
    if front == "stopped":
        return "stopped", R, front
    if plan_shape(plan_step(trace)["plan"]) != "chain":
        return "no_chain", R, front
    return "intact", R, front


def best_pos(trace, k, ids):
    """The best position (from 1) of one of ids in a list lookup k was shown."""
    return min((s["shown"].index(c) + 1 for s in keep_steps(trace, k) for c in ids if c in s["shown"]),
               default="")


def bridge_part(sub, path):
    """The lookup as asked shares a word with the bridge without holding all of
    it ("Weimar" for "Weimar Republic"): the bridge named in a shorter form."""
    q = sub.get("sub_question") or ""
    return not _inside(path[-2][0], q) and bool(words(path[-2][0]) & words(q))


def long_gold(golds):
    """Every gold form is more than four words: a clause, not a name."""
    return all(len(normalize(g).split()) > 4 for g in golds)


def repeats(pred, answer):
    p, a = normalize(pred), normalize(answer)
    return bool(p) and bool(a) and (p == a or _inside(a, pred) or _inside(pred, answer))


def facts(rows, traces, paths, base_rows=None, base=None):
    """One dict per dropped wrong answer of the run."""
    out = []
    for i, r in rows.items():
        q, golds, path, texts = paths[i]
        t = traces[i]
        if float(r["em"]) == 1.0 or place_of(t, golds, texts) != "dropped":
            continue
        hold = holders(t, golds, texts)
        subs = lookups(t)
        brk, R, front = chain_break(t, golds, path)
        got = any(path[-1][1] in h["retrieved"] for h in t["hops"])
        row = {"id": i, "hops": len(path), "lookups": len(subs), "shape": plan_shape(plan_step(t)["plan"]),
               "holder": holder_role(hold, path), "shown": shown_where(t, hold),
               "answer_shown": shown_where(t, {path[-1][1]}) if got else "not_retrieved",
               "break": brk, "R": R, "front": front,
               "reply_gold": int(any(_inside(g, r.get("answer_pred", "")) for g in golds)),
               "long_gold": int(long_gold(golds))}
        k, seen = deciding(t, hold)
        if k is None:
            row.update(deciding="", is_last="", seen="", asked="", bridge_part="", answer="", kept="",
                       answer_from="", pos="", reply_repeats="")
        else:
            kept = [c for s in keep_steps(t, k) for c in s.get("kept", [])]
            row.update(deciding=k + 1, is_last=int(k == len(subs) - 1), seen=holder_role(seen, path),
                       asked=asked_kind(subs[k], path), bridge_part=int(bridge_part(subs[k], path)),
                       answer=answer_kind(subs[k], golds, path),
                       kept="other" if kept else "nothing", answer_from=answer_from(t, k, texts),
                       pos=best_pos(t, k, seen),
                       reply_repeats=int(repeats(r.get("answer_pred", ""), subs[k]["sub_answer"])))
        if base is not None:
            row["base_place"] = "right" if float(base_rows[i]["em"]) == 1.0 else \
                place_of(base[i], golds, texts)
        out.append(row)
    return out


def by_table(f):
    groups = sorted({r["hops"] for r in f})
    cols = (("holder", HOLDER), ("shown", SHOWN), ("answer_shown", SHOWN + ("not_retrieved",)),
            ("seen", HOLDER), ("asked", ASKED), ("answer", ANSWER), ("kept", KEPT),
            ("answer_from", FROM), ("break", BREAK),
            ("front", ("reached_all", "stopped", "not_retrieved", "not_kept", "kept")))
    out = []
    for h in groups + ["all"]:
        qs = [r for r in f if h == "all" or r["hops"] == h]
        row = {"hops": h, "dropped": len(qs), "one_lookup": sum(r["lookups"] == 1 for r in qs),
               "is_last": sum(r["is_last"] == 1 for r in qs)}
        for name, values in cols:
            row.update({f"{name}_{v}": sum(r[name] == v for r in qs) for v in values})
        row["pos_1"] = sum(r["pos"] == 1 for r in qs)
        for c in ("bridge_part", "reply_repeats", "reply_gold", "long_gold"):
            row[c] = sum(r[c] == 1 for r in qs)
        if qs and "base_place" in qs[0]:
            for p in ("right", "in_context", "dropped", "not_retrieved"):
                row[f"base_{p}"] = sum(r["base_place"] == p for r in qs)
        out.append(row)
    return out


def keep_case(trace, path):
    """(best position, kept) for the first lookup that names the bridge and is
    shown the answer's paragraph, or None."""
    c = path[-1][1]
    for k, s in enumerate(lookups(trace)):
        if asked_kind(s, path) != "bridge_named":
            continue
        pos = best_pos(trace, k, {c})
        if pos != "":
            return pos, any(c in (x.get("kept") or []) for x in keep_steps(trace, k))
    return None


def keep_table(rows, traces, paths):
    cases = {}
    for i, r in rows.items():
        got = keep_case(traces[i], paths[i][2])
        if got is not None:
            cases[i] = got + (float(r["em"]) == 1.0,)
    out = []
    for outcome in ("right", "wrong", "all"):
        for name, lo, hi in POS + (("all", 1, 99),):
            cs = [c for c in cases.values() if lo <= c[0] <= hi
                  and (outcome == "all" or c[2] == (outcome == "right"))]
            out.append({"outcome": outcome, "pos": name, "n": len(cs), "kept": sum(c[1] for c in cs),
                        "kept_share": round(sum(c[1] for c in cs) / len(cs), 4) if cs else ""})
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
    out = Path(a.results_dir)
    write(out / f"{a.out}_rows.csv", f)
    for name, table in (("by", by_table(f)), ("keep", keep_table(rows, traces, paths))):
        write(out / f"{a.out}_{name}.csv", table)
        for r in table:
            print(r)


if __name__ == "__main__":
    main()
