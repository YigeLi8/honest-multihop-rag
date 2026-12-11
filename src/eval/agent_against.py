"""What two systems were handed when one read the answer string and answered
wrong and the other answered right, read from their traces with no model
(docs/plan.md, Stage 6b, From the traces, 11 Dec).

    python -m src.eval.agent_against \
        --base hybrid_ircot_guard_titles_unsup_hotpot_confirm+hybrid_ircot_guard_titles_unsup_hotpot_confirm2 \
        --arm orchestrator_guard_wide_unsup_keepans_thin_hotpot_confirm+orchestrator_guard_wide_unsup_keepans_thin_hotpot_confirm2 \
        --out agent_against_p1_hotpot_heldout

agent_moves --pair places each answer one system won or lost; this says what
each one read on the questions where the place is the read. Groups, on the
same question ids in both runs:

  lost        the arm read the string (agent_losses.place_of in_context) and
              was wrong, the base was right: by_place's lost_in_context
  won         the base read the string and was wrong, the arm was right:
              by_place's won_in_context
  both_wrong  both read the string, both wrong
  both_right  both read the string, both right

Writes

  results/<out>_groups.csv  per group and question type (all, bridge,
                            comparison), for each side (arm_, base_): the
                            mean sentences and paragraphs read, how many
                            read a sentence holding the string (a right base
                            need not have), the mean position of the first
                            such sentence over those, how many had it first, how many read
                            every gold sentence and every gold paragraph
                            (one of its sentences); for the arm, how the
                            first string sentence was read (agent_moves.HOW)
  results/<out>_kind.csv    the lost and the won by what the wrong side's
                            reply was (agent_reads.READS), with how many of
                            those read every gold sentence, how many had a
                            lookup come back with the gold (the arm only),
                            and how many wrong replies are also in a sentence
                            the right side read

What was read is agent_reads.read_ids: the notebook; with "+thin" the notebook
and then everything else retrieved; with "+fallback" or no notebook (ircot),
everything retrieved. Gold (answers, gold sentence ids) is read only to place,
score and count coverage.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from src.eval.agent_losses import holds, load_gold, load_run, write
from src.eval.agent_moves import HOW, how_read, outcome
from src.eval.agent_reads import READS, gold_position, load_questions, lookup_echo, read_ids, \
    read_kind
from src.eval.agent_traces import load_titles, title_of

GROUPS = ("lost", "won", "both_wrong", "both_right")


def group_of(ob, oa):
    """The group of one question from its outcome in base and arm, or None."""
    if oa == "in_context" and ob == "right":
        return "lost"
    if ob == "in_context" and oa == "right":
        return "won"
    if ob == oa == "in_context":
        return "both_wrong"
    return None


def load_gold_ids(data_files, ids):
    """{id: gold sentence ids} (outcome only)."""
    want, out = set(ids), {}
    for data_file in data_files:
        with open(data_file) as f:
            for line in f:
                if line[:80].split('"')[3] in want:
                    d = json.loads(line)
                    out[d["id"]] = list(d.get("gold_chunk_ids", []))
    return out


def read_facts(trace, golds, texts, gold_ids):
    """What one system read on one question."""
    read = read_ids(trace)
    rs, titles = set(read), {title_of(c) for c in read}
    pos = gold_position(trace, golds, texts)
    return {"sents": len(read), "paras": len(titles), "pos": pos,
            "first": int(pos == 1),
            "gold_sents": int(bool(gold_ids) and set(gold_ids) <= rs),
            "gold_paras": int(bool(gold_ids) and {title_of(c) for c in gold_ids} <= titles)}


def in_read_of(pred, trace, texts):
    """The reply is in a sentence this trace read."""
    return int(any(holds(texts.get(c, ""), pred) for c in read_ids(trace)))


def tables(base, arm, gold, gold_ids, titles, questions):
    (brows, btr), (arows, atr) = base, arm
    assert set(brows) == set(arows), "the two runs must hold the same question ids"
    grp = {}
    for i in brows:
        ob = outcome(brows[i], btr[i], *gold[i])
        oa = outcome(arows[i], atr[i], *gold[i])
        g = group_of(ob, oa)
        if g is None and ob == oa == "right":
            # both right, and both read the string: the reference group
            if outcome({"em": "0"}, atr[i], *gold[i]) == "in_context" and \
                    outcome({"em": "0"}, btr[i], *gold[i]) == "in_context":
                g = "both_right"
        if g:
            grp[i] = g
    fa = {i: read_facts(atr[i], *gold[i], gold_ids[i]) for i in grp}
    fb = {i: read_facts(btr[i], *gold[i], gold_ids[i]) for i in grp}

    gtab = []
    for g in GROUPS:
        for qt in ("all", "bridge", "comparison"):
            qs = [i for i in grp if grp[i] == g and (qt == "all" or arows[i]["qtype"] == qt)]
            row = {"group": g, "qtype": qt, "n": len(qs)}
            for side, f in (("arm", fa), ("base", fb)):
                n = len(qs) or 1
                row.update({f"{side}_sents": round(sum(f[i]["sents"] for i in qs) / n, 2),
                            f"{side}_paras": round(sum(f[i]["paras"] for i in qs) / n, 2),
                            f"{side}_string": len([i for i in qs if f[i]["pos"]]),
                            f"{side}_pos": round(sum(f[i]["pos"] or 0 for i in qs)
                                                 / (len([i for i in qs if f[i]["pos"]]) or 1), 2),
                            f"{side}_first": sum(f[i]["first"] for i in qs),
                            f"{side}_gold_sents": sum(f[i]["gold_sents"] for i in qs),
                            f"{side}_gold_paras": sum(f[i]["gold_paras"] for i in qs)})
            hows = [how_read(atr[i], *gold[i]) for i in qs]
            row.update({f"arm_{h}": hows.count(h) for h in HOW})
            gtab.append(row)

    ktab = []
    for g, (wrows, wtr, rtr, wf) in (("lost", (arows, atr, btr, fa)),
                                     ("won", (brows, btr, atr, fb))):
        qs = [i for i in grp if grp[i] == g]
        kind = {i: read_kind(wrows[i]["answer_pred"], gold[i][0], questions[i], titles[i],
                             wtr[i], gold[i][1], wrows[i]["qtype"]) for i in qs}
        for k in READS + ("all",):
            ks = [i for i in qs if k == "all" or kind[i] == k]
            if not ks:
                continue
            ktab.append({"group": g, "kind": k, "n": len(ks),
                         "bridge": sum(wrows[i]["qtype"] == "bridge" for i in ks),
                         "wrong_side_gold_sents": sum(wf[i]["gold_sents"] for i in ks),
                         "lookup_right": sum(lookup_echo(wrows[i]["answer_pred"], gold[i][0],
                                                         wtr[i])[1] for i in ks)
                         if g == "lost" else "",
                         "reply_in_right_read": sum(in_read_of(wrows[i]["answer_pred"], rtr[i],
                                                               gold[i][1]) for i in ks)})
    return gtab, ktab


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", nargs="+", default=["data/processed/hotpotqa_dev.jsonl"])
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    base = load_run(args.results, args.base)
    arm = load_run(args.results, args.arm)
    ids = base[0]
    t = tables(base, arm, load_gold(args.data, ids), load_gold_ids(args.data, ids),
               load_titles(args.data, ids), load_questions(args.data, ids))
    out = Path(args.results) / args.out
    for name, tab in zip(("groups", "kind"), t):
        write(f"{out}_{name}.csv", tab)
        print(f"== {name}")
        w = csv.DictWriter(sys.stdout, fieldnames=list(tab[0]))
        w.writeheader()
        w.writerows(tab)


if __name__ == "__main__":
    main()
