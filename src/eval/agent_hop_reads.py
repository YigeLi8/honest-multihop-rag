"""The read with the answer string there, on MuSiQue, by the gold hops, read
from one or two runs' traces with no model (docs/plan.md, Stage 6b, From the
traces).

    python -m src.eval.agent_hop_reads \
        --runs orchestrator_guard_wide_unsup_keepans_thin_musique_explore \
               hybrid_ircot_guard_titles_unsup_musique_explore \
        --data-file data/processed/musique_dev.jsonl --out agent_hop_reads_musique_explore

agent_reads puts a wrong reply whose gold string was in what was read
(agent_losses.place_of == in_context) in one of its kinds by string tests
against the question and the gold paragraphs' titles. MuSiQue's titles are
seldom the entities a hop answers with, so most of its wrong reads fall to
same_sentence, in_read or nowhere there. Here the same wrong reads are set
against the question's own hops (reasoning_path: each hop's answer and the
one paragraph that holds it):

  reply      what the reply holds, the first that holds (REPLY):
               part_gold   a span inside or around the gold (agent_losses.reply_of)
               hop_answer  an intermediate hop's answer (agent_hops.pred_bridge)
               other       neither
  hop        for hop_answer, which hop (1-based) of how many: the latest
             one whose answer the reply holds
  source     the paragraph the reply's string is in, the first that holds
             (SOURCE): the answer's own paragraph (the last hop's), an
             earlier hop's paragraph, another paragraph read, a paragraph
             retrieved and not read, none
  answer_read  the last hop's paragraph is among what was read; when it is
             not, the gold string was read in some other paragraph
  read_pos   1-based position of the answer's paragraph in what was read
  repeats_last  the reply equals the last lookup's answer (agents only)
  last_right    the last lookup's answer holds the gold (agents only)

Writes results/<out>_rows.csv (one row per wrong read, no text) and
results/<out>_reply.csv (per run and number of hops: the counts of each
reply, hop and source, each reply among those from the answer's own
paragraph, answer_read, and for agents repeats_last and last_right). The tests are agent_hops' string match (normalized, the gold
inside the other string), so a reply in a shorter form than its hop's
answer ("Drew" for "Kevin Drew") is "other", and one long enough to hold a
hop's answer by chance is hop_answer. Gold is read only to place and score.
"""
import argparse
from collections import Counter
from pathlib import Path

from src.eval.agent_hops import _inside, load_paths, pred_bridge
from src.eval.agent_losses import load_run, place_of, reply_of, write
from src.eval.agent_reads import read_ids, retrieved_ids
from src.eval.agent_traces import lookups
from src.eval.answer_metrics import em

REPLY = ("part_gold", "hop_answer", "other")
SOURCE = ("answer_para", "hop_para", "other_read", "retrieved_only", "none")


def reply_class(pred, golds, path):
    """(one of REPLY, the 1-based hop whose answer the reply holds or 0)."""
    if reply_of(pred, golds) in ("inside_gold", "around_gold"):
        return "part_gold", 0
    if pred_bridge(pred, golds, path):
        return "hop_answer", max(j + 1 for j, (a, _) in enumerate(path[:-1]) if _inside(a, pred))
    return "other", 0


def reply_source(pred, path, trace, texts):
    """Which paragraph the reply's string is in (one of SOURCE)."""
    def has(c):
        return _inside(pred, texts.get(c, ""))
    read = read_ids(trace)
    last = path[-1][1]
    if last in read and has(last):
        return "answer_para"
    if any(c in read and has(c) for _, c in path[:-1]):
        return "hop_para"
    if any(has(c) for c in read):
        return "other_read"
    if any(has(c) for c in retrieved_ids(trace)):
        return "retrieved_only"
    return "none"


def last_lookup(pred, golds, trace):
    """(the reply equals the last lookup's answer, that answer holds the gold),
    or (None, None) for a run with no lookups."""
    subs = lookups(trace)
    if not subs:
        return None, None
    a = subs[-1].get("sub_answer") or ""
    return em(a, pred) == 1.0, any(_inside(g, a) for g in golds)


def facts(name, rows, traces, paths):
    out = []
    for i, r in rows.items():
        q, golds, path, texts = paths[i]
        if float(r["em"]) == 1.0 or place_of(traces[i], golds, texts) != "in_context":
            continue
        pred = r["answer_pred"]
        reply, hop = reply_class(pred, golds, path)
        read = read_ids(traces[i])
        last = path[-1][1]
        rep, right = last_lookup(pred, golds, traces[i])
        out.append({"run": name, "id": i, "hops": len(path), "reply": reply, "hop": hop,
                    "source": reply_source(pred, path, traces[i], texts),
                    "answer_read": int(last in read),
                    "read_pos": read.index(last) + 1 if last in read else "",
                    "n_read": len(read),
                    "repeats_last": "" if rep is None else int(rep),
                    "last_right": "" if right is None else int(right)})
    return out


def reply_table(f):
    out = []
    for name in dict.fromkeys(r["run"] for r in f):
        mine = [r for r in f if r["run"] == name]
        for h in sorted({r["hops"] for r in mine}) + ["all"]:
            qs = [r for r in mine if h == "all" or r["hops"] == h]
            row = {"run": name, "hops": h, "wrong_read": len(qs)}
            row.update({k: sum(r["reply"] == k for r in qs) for k in REPLY})
            hops = Counter(r["hop"] for r in qs if r["reply"] == "hop_answer")
            row.update({f"hop{j}": hops.get(j, 0) for j in (1, 2, 3)})
            row.update({f"src_{k}": sum(r["source"] == k for r in qs) for k in SOURCE})
            row.update({f"answer_para_{k}": sum(r["source"] == "answer_para" and r["reply"] == k
                                                for r in qs) for k in REPLY})
            row["answer_read"] = sum(r["answer_read"] for r in qs)
            row["hop_answer_with_answer_read"] = sum(r["answer_read"] and r["reply"] == "hop_answer"
                                                     for r in qs)
            if any(r["repeats_last"] != "" for r in qs):
                row["repeats_last"] = sum(r["repeats_last"] == 1 for r in qs)
                row["last_right"] = sum(r["last_right"] == 1 for r in qs)
                row["last_right_hop_answer"] = sum(r["last_right"] == 1 and r["reply"] == "hop_answer"
                                                   for r in qs)
            out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data-file", default="data/processed/musique_dev.jsonl")
    ap.add_argument("--results", dest="results_dir", default="results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    f, paths = [], None
    for name in a.runs:
        rows, traces = load_run(a.results_dir, name)
        paths = paths or load_paths(a.data_file, rows)
        assert set(rows) <= set(paths), "ids missing from the data file"
        f += facts(name, rows, traces, paths)
    out = Path(a.results_dir)
    write(out / f"{a.out}_rows.csv", f)
    table = reply_table(f)
    write(out / f"{a.out}_reply.csv", table)
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
