"""Whether what the exploration fold's traces said about the agent's wrong
answers holds on the held-out questions, with no model (docs/plan.md, Stage
6b, From the traces, 4 Dec).

    python -m src.eval.agent_heldout --out agent_heldout_hotpot \
        --group explore=orchestrator_guard_wide_unsup_keepans_thin_hotpot_explore \
        --group confirm=orchestrator_guard_wide_unsup_keepans_thin_hotpot_confirm \
        --group confirm2=orchestrator_guard_wide_unsup_keepans_thin_hotpot_confirm2 \
        --heldout confirm confirm2

The counts of 16 Nov to 25 Nov were read on the fold the Stage 6b changes
were chosen on. Once the confirmation has landed, the same agent's traces on
the confirmation folds are fresh questions for those counts. Each group is
one run (or a+b, as agent_losses reads it); every question gets the facts of
`facts`, and results/<out>_shares.csv has one row per count:

  section  place     wrong answers by where the gold string was (PLACES),
                     of all wrong
           read      the wrong ones with the string read, by kind of reply
                     (agent_reads.READS), of those; with two sums the 17 Nov
                     reading used: not_credited (a span inside or around the
                     gold, or the gold's words) and stop_short (a gold
                     paragraph's title given while some lookup came back
                     with the gold)
           break     the dropped ones by what broke the chain first
                     (agent_traces.CHAIN), of the dropped
           shape     EM of bridge questions by plan shape, of that shape
           source    EM of bridge questions by whose answer the final one
                     repeats (agent_echoes.ECHO), of that source
           lookup    wrong answers where some lookup came back with the gold,
                     of all wrong
           drop      the dropped ones by their deciding lookup (agent_drops,
                     24 Nov), of the dropped: it is the last lookup, what it
                     asked (agent_drops.ASKED), what it kept (KEPT), where its
                     answer string is (FROM), and a holder at the top of a
                     list it was shown (pos1); none when no keep step was
                     shown a holder

with k, n, the share and its Wilson interval for every group, then the
held-out groups pooled against the first group: the difference and a
Newcombe interval. The groups are different questions, so the difference is
between two independent proportions, not a paired one. All tests are the
string tests of the modules they come from, and gold is read only to place
and score.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

from src.eval.agent_drops import ASKED, FROM, KEPT, answer_from, asked, deciding, holder_place, kept_kind
from src.eval.agent_echoes import ECHO, echo_of, sub_right
from src.eval.agent_losses import PLACES, load_gold, load_run, place_of, write
from src.eval.agent_reads import READS, load_questions, read_kind
from src.eval.agent_traces import CHAIN, first_break, holders, load_titles, lookups, plan_shape, plan_step
from src.eval.stats import wilson_ci

SHAPES = ("one", "parallel", "chain")
NOT_CREDITED = ("inside_gold", "around_gold", "gold_words")


def facts(rows, traces, gold, titles, questions):
    """{id: dict}: qtype, right, place (wrong only), read kind (wrong with the
    string read), break and drop (dropped only), plan shape, source,
    sub_gold."""
    out = {}
    for i, r in rows.items():
        t, (golds, texts) = traces[i], gold[i]
        right = bool(float(r["em"]))
        f = {"qtype": r["qtype"], "right": right, "place": None, "kind": None, "break": None,
             "drop": None,
             "shape": plan_shape(plan_step(t)["plan"]), "source": echo_of(r["answer_pred"], t),
             "sub_gold": sub_right(t, golds)}
        if not right:
            f["place"] = place_of(t, golds, texts)
            if f["place"] == "in_context":
                f["kind"] = read_kind(r["answer_pred"], golds, questions[i], titles[i], t, texts,
                                      r["qtype"])
            elif f["place"] == "dropped":
                f["break"] = first_break(t, r["qtype"], titles[i],
                                         plan_step(t).get("question", ""))[0]
                f["drop"] = drop_facts(t, golds, texts, titles[i])
        out[i] = f
    return out


def drop_facts(trace, golds, texts, gold_titles):
    """The deciding lookup of a dropped question (agent_drops.deciding):
    {last, asked, kept, from, pos1}, or None when no keep step was shown a
    holder."""
    k, seen = deciding(trace, holders(trace, golds, texts))
    if k is None:
        return None
    question = plan_step(trace).get("question", "")
    return {"last": k == len(lookups(trace)) - 1,
            "asked": asked(lookups(trace)[k]["sub_question"], question, seen, golds),
            "kept": kept_kind(trace, k, seen), "from": answer_from(trace, k, texts),
            "pos1": holder_place(trace, k, seen, gold_titles)[2] == 1}


def counts(f):
    """[(section, item, of, k, n)] for one group's facts."""
    ids = list(f)
    wrong = [i for i in ids if not f[i]["right"]]
    read = [i for i in wrong if f[i]["place"] == "in_context"]
    dropped = [i for i in wrong if f[i]["place"] == "dropped"]
    bridge = [i for i in ids if f[i]["qtype"] == "bridge"]
    out = [("all", "em", "all questions", sum(f[i]["right"] for i in ids), len(ids))]
    out += [("place", p, "wrong", sum(f[i]["place"] == p for i in wrong), len(wrong))
            for p in PLACES]
    out += [("read", k, "wrong, string read", sum(f[i]["kind"] == k for i in read), len(read))
            for k in READS]
    out.append(("read", "not_credited", "wrong, string read",
                sum(f[i]["kind"] in NOT_CREDITED for i in read), len(read)))
    out.append(("read", "stop_short", "wrong, string read",
                sum(f[i]["kind"] == "bridge_entity" and f[i]["sub_gold"] for i in read), len(read)))
    out += [("break", b, "dropped", sum(f[i]["break"] == b for i in dropped), len(dropped))
            for b in CHAIN]
    for s in SHAPES:
        qs = [i for i in bridge if f[i]["shape"] == s]
        out.append(("shape", s, "bridge, EM", sum(f[i]["right"] for i in qs), len(qs)))
    for s in ECHO:
        qs = [i for i in bridge if f[i]["source"] == s]
        out.append(("source", s, "bridge, EM", sum(f[i]["right"] for i in qs), len(qs)))
    out.append(("lookup", "sub_gold", "wrong", sum(f[i]["sub_gold"] for i in wrong), len(wrong)))
    d = [f[i]["drop"] for i in dropped if f[i]["drop"]]
    n = len(dropped)
    out += [("drop", "last", "dropped", sum(x["last"] for x in d), n)]
    out += [("drop", f"asked_{a}", "dropped", sum(x["asked"] == a for x in d), n) for a in ASKED]
    out += [("drop", f"kept_{k}", "dropped", sum(x["kept"] == k for x in d), n) for k in KEPT]
    out += [("drop", f"from_{w}", "dropped", sum(x["from"] == w for x in d), n) for w in FROM]
    out.append(("drop", "pos1", "dropped", sum(x["pos1"] for x in d), n))
    return out


def newcombe(k1, n1, k2, n2):
    """p2 - p1 and its 95% Newcombe (hybrid Wilson) interval, for two
    independent proportions."""
    if not n1 or not n2:
        return None, None, None
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_ci(k1, n1)
    l2, u2 = wilson_ci(k2, n2)
    d = p2 - p1
    return (d, d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2),
            d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2))


def shares(groups, heldout):
    """groups: [(name, counts)] in order, the first the reference; heldout:
    the names pooled against it. One dict per count."""
    rows = []
    ref = groups[0][0]
    for j, (section, item, of, _, _) in enumerate(groups[0][1]):
        row = {"section": section, "item": item, "of": of}
        for name, c in groups:
            assert c[j][:2] == (section, item)
            k, n = c[j][3], c[j][4]
            lo, hi = wilson_ci(k, n)
            row.update({f"{name}_k": k, f"{name}_n": n,
                        f"{name}_share": round(k / n, 4) if n else "",
                        f"{name}_lo": round(lo, 4) if n else "",
                        f"{name}_hi": round(hi, 4) if n else ""})
        k1, n1 = row[f"{ref}_k"], row[f"{ref}_n"]
        k2 = sum(row[f"{h}_k"] for h in heldout)
        n2 = sum(row[f"{h}_n"] for h in heldout)
        lo, hi = wilson_ci(k2, n2)
        d, dlo, dhi = newcombe(k1, n1, k2, n2)
        row.update({"heldout_k": k2, "heldout_n": n2,
                    "heldout_share": round(k2 / n2, 4) if n2 else "",
                    "heldout_lo": round(lo, 4) if n2 else "",
                    "heldout_hi": round(hi, 4) if n2 else "",
                    "diff": round(d, 4) if d is not None else "",
                    "diff_lo": round(dlo, 4) if d is not None else "",
                    "diff_hi": round(dhi, 4) if d is not None else ""})
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help="name=run, the first the reference")
    ap.add_argument("--heldout", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", nargs="+", default=["data/processed/hotpotqa_dev.jsonl"])
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    groups = []
    for g in args.group:
        name, run = g.split("=", 1)
        rows, traces = load_run(args.results, run)
        gold = load_gold(args.data, rows)
        assert len(gold) == len(rows), f"{run}: gold missing for {len(rows) - len(gold)} ids"
        f = facts(rows, traces, gold, load_titles(args.data, rows), load_questions(args.data, rows))
        groups.append((name, counts(f)))
    assert all(h in {n for n, _ in groups[1:]} for h in args.heldout)
    t = shares(groups, args.heldout)
    write(f"{Path(args.results) / args.out}_shares.csv", t)
    w = csv.DictWriter(sys.stdout, fieldnames=list(t[0]))
    w.writeheader()
    w.writerows(t)


if __name__ == "__main__":
    main()
