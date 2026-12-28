#!/usr/bin/env python3
"""Write docs/readme_draft.md from committed results files.

    python scripts/readme_draft.py [--results results] [--out docs/readme_draft.md]

The draft is what README.md could become; README.md itself is edited by hand.
Every number in the draft is read here from a file under results/ and the
file is named next to it, so re-running this after the Mac commits a new run
rewrites the tables instead of leaving copied numbers behind. The prose is
fixed text; where it states a direction (lower, level, above) it is checked
against the numbers it sits on and the script stops if one no longer holds.

Nothing here needs the model. The agent's confirmation runs are read since
preregistration 3 landed (1 Dec); its Holm step over P2 and P3 is redone here
from the per-question files, since the scoring files' p_holm column holds each
test's raw p (preregistration 3, Deviations). Preregistration 4 (13 Dec, the
same agent against ircot voted over three chains) is read the same way, M1's
exact p recomputed from the runs. The development rows stay in the draft,
labelled as chosen on the folds they are measured on, and so do the runs on
musique and 2wiki, which are on exploration folds only.
"""
import argparse
import csv
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.agent_heldout import newcombe  # noqa: E402
from src.eval.stats import holm, mcnemar, paired_bootstrap  # noqa: E402

DATASETS = ("hotpot", "musique", "2wiki")


class Results:
    def __init__(self, root):
        self.root = Path(root)
        self.used = []

    def rows(self, name):
        path = self.root / name
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if name not in self.used:
            self.used.append(name)
        return rows

    def row(self, name, **match):
        hits = [r for r in self.rows(name) if all(r.get(k) == v for k, v in match.items())]
        if len(hits) != 1:
            raise SystemExit(f"{name}: expected one row for {match}, found {len(hits)}")
        return hits[0]

    def exists(self, name):
        return (self.root / name).exists()


def f3(x):
    return f"{float(x):.3f}"


def sd(x):
    """Signed, three places."""
    return f"{float(x):+.3f}"


def ci(lo, hi):
    return f"[{float(lo):+.3f}, {float(hi):+.3f}]"


def pv(x):
    if x in ("", None):
        return "-"
    x = float(x)
    if x == 0.0:
        return "< 1e-4"
    return f"{x:.2g}" if x < 0.001 else f"{x:.3f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def check(cond, what):
    if not cond:
        raise SystemExit(f"the draft's text no longer holds: {what}")


RUN_LABEL = {
    "bm25": "bm25, single hop, k=10",
    "bm25_k13": "bm25, single hop, k=13",
    "bm25_k7": "bm25, single hop, k=7",
    "hybrid": "hybrid, single hop",
    "hybrid_ircot": "hybrid ircot, k=10",
    "hybrid_ircot_rerank": "hybrid ircot, rerank 20->5",
}


def label(run, ds):
    return RUN_LABEL.get(run.replace(f"_{ds}_confirm", ""), run)


# ------------------------------------------------------------------ sections

def confirm_tables(R):
    parts = []
    for ds in DATASETS:
        name = f"{ds}_confirm_decomposition.csv"
        rows = []
        for r in R.rows(name):
            rows.append([label(r["run"], ds), r["n"], f3(r["em"]), f3(r["f1"]), f3(r["retrieval_correct"]),
                         f"{f3(r['illusion'])} [{f3(r['illusion_lo'])}, {f3(r['illusion_hi'])}]",
                         f3(r["illusion_share_of_correct"]), f3(r["closed_book_em"])])
        parts.append(f"{ds}, confirmation fold (`results/{name}`):\n\n" + table(
            ["config", "n", "EM", "F1", "retrieval correct", "cell [95% Wilson]", "cell / right answers",
             "closed book EM"], rows))
    return "\n\n".join(parts)


def prereg_table(R):
    name = "confirm_prereg.csv"
    rows = []
    for h in ("H1", "H4", "H2", "H3a", "H3b"):
        r = R.row(name, hypothesis=h)
        rows.append([h, r["metric"], f"{r['a'].replace('_hotpot_confirm', '')} -> {r['b'].replace('_hotpot_confirm', '')}",
                     f"{f3(r['value_a'])} -> {f3(r['value_b'])}", f"{sd(r['diff'])} {ci(r['ci_lo'], r['ci_hi'])}",
                     f"{int(float(r['only_a']))} / {int(float(r['only_b']))}", pv(r["holm_p"]), r["verdict"]])
    h1 = R.row(name, hypothesis="H1")
    check(float(h1["ci_hi"]) < 0, "H1's interval is below zero")
    return table(["test", "metric", "a -> b", "value", "diff [95% CI]", "only a / only b", "Holm p", "verdict"],
                 rows) + f"\n\n(`results/{name}`; the rules are in `docs/preregistration.md`.)"


CAUSES = ("parametric", "yesno", "shortcut", "paragraph", "partial", "none")


def decomposition_table(R):
    rows = []
    for ds in DATASETS:
        name = f"{ds}_confirm_decomposition.csv"
        r = R.row(name, run=f"bm25_{ds}_confirm")
        cell = round(float(r["illusion"]) * int(r["n"]))
        counts = [int(r[c]) for c in CAUSES]
        check(sum(counts) == cell, f"{name}: the causes add up to the cell")
        check(int(r["unexplained"]) == sum(int(r[c]) for c in ("paragraph", "partial", "none")),
              f"{name}: unexplained is paragraph + partial + none")
        rows.append([ds, r["n"], cell] + counts + [r["unexplained"], r["alt_shortcut"], f"`{name}`"])
    shortcut_largest = all(int(R.row(f"{ds}_confirm_decomposition.csv", run=f"bm25_{ds}_confirm")["shortcut"])
                           >= int(R.row(f"{ds}_confirm_decomposition.csv", run=f"bm25_{ds}_confirm")[c])
                           for ds in ("hotpot", "musique") for c in CAUSES)
    check(shortcut_largest, "shortcut is the largest cause on hotpot and musique")
    check(all(int(R.row(f"{ds}_confirm_decomposition.csv", run=f"bm25_{ds}_confirm")["alt_shortcut"])
              > int(R.row(f"{ds}_confirm_decomposition.csv", run=f"bm25_{ds}_confirm")[f"alt_{c}"])
              for ds in DATASETS for c in CAUSES if c != "shortcut"),
          "shortcut is the largest cause under the evidence-first order on all three")
    return table(["dataset", "n", "cell"] + list(CAUSES) + ["unexplained", "shortcut, evidence-first order", "file"],
                 rows)


def interventions_table(R):
    rows = []
    for ds in DATASETS:
        name = f"interventions_{ds}_confirm_summary.csv"
        for r in R.rows(name):
            rows.append([ds, r["arm"], r["n"], f"{f3(r['em'])} [{f3(r['em_lo'])}, {f3(r['em_hi'])}]",
                         f3(r["closed_book_em_same_ids"]), f3(r["n_ctx_mean"])])
    paired = []
    for ds in DATASETS:
        name = f"interventions_{ds}_confirm_paired.csv"
        for a, b in (("gold", "answer_only"), ("bridge_only", "answer_only"), ("closed_book", "bridge_only")):
            r = R.row(name, a=a, b=b)
            paired.append([ds, f"{a} -> {b}", r["n"], f"{f3(r['em_a'])} -> {f3(r['em_b'])}",
                           f"{sd(r['diff'])} {ci(r['ci_lo'], r['ci_hi'])}", f"{r['only_a']} / {r['only_b']}",
                           pv(r["holm_p"])])
    return (table(["dataset", "context given", "n", "EM [95% Wilson]", "closed book, same ids", "sentences"], rows)
            + "\n\n(`results/interventions_{hotpot,musique,2wiki}_confirm_summary.csv`)\n\n"
            + table(["dataset", "a -> b", "n", "EM", "diff [95% CI]", "only a / only b", "Holm p"], paired)
            + "\n\n(`results/interventions_{hotpot,musique,2wiki}_confirm_paired.csv`)")


def stop_table(R):
    rows = []
    for name, run in (("hotpot_stop_audit_summary.csv", "hybrid_ircot_hotpot_confirm"),
                      ("musique_stop_audit_summary.csv", "hybrid_ircot_musique_confirm")):
        for r in R.rows(name):
            if r["run"] != run:
                continue
            rows.append([run.replace("_confirm", ""), r["stop_reason"], r["n"], f3(r["share"]),
                         f"{f3(r['em'])} [{f3(r['em_lo'])}, {f3(r['em_hi'])}]", f3(r["retrieval_correct"]),
                         f3(r["premature"]), f3(r["never_complete"]), f3(r["mean_hops"])])
    return table(["run, confirm", "stop", "n", "share", "EM [95% Wilson]", "retrieval correct",
                  "stopped with gold missing", "gold never complete", "hops"], rows) + \
        "\n\n(`results/hotpot_stop_audit_summary.csv`, `results/musique_stop_audit_summary.csv`)"


def stop_note(R):
    out = []
    for name, run in (("hotpot_stop_audit_summary.csv", "hybrid_ircot_hotpot_confirm"),
                      ("musique_stop_audit_summary.csv", "hybrid_ircot_musique_confirm")):
        a = R.row(name, run=run, stop_reason="all")
        out.append(f"{f3(a['premature'])} of the {run.split('_')[2]} questions (EM {f3(a['em_premature'])} on them, "
                   f"against {f3(a['em_complete'])} where the gold was complete)")
        check(float(a["em_premature"]) < float(a["em_complete"]), f"{name}: premature stops answer worse")
        by = {r["stop_reason"]: float(r["retrieval_correct"]) for r in R.rows(name) if r["run"] == run}
        check(by["max_hops"] == max(by[k] for k in ("max_hops", "done", "repeated_query")),
              f"{name}: the capped runs have the highest retrieval correct")
    return textwrap.fill("On the confirmation folds a premature stop ends " + " and ".join(out) +
                         ". The cap is not where the evidence is lost: a run that hits it has the highest "
                         "retrieval correct of the three on both datasets.", 76)


def qa_column(R, name, col):
    return {r["id"]: float(r[col]) for r in R.rows(name)}


def paired_runs(R, a, b, col):
    xa, xb = qa_column(R, a, col), qa_column(R, b, col)
    ids = [i for i in xa if i in xb]
    va, vb = [xa[i] for i in ids], [xb[i] for i in ids]
    d, lo, hi = paired_bootstrap(va, vb)
    oa, ob, p = mcnemar([int(v) for v in va], [int(v) for v in vb])
    return len(ids), sum(va) / len(ids), sum(vb) / len(ids), d, lo, hi, oa, ob, p


def gates_table(R):
    rows = []
    # 1. routing: the best routed row of each dataset's arms table
    for ds, name in (("hotpot", "hotpot_arms_routed.csv"), ("musique", "musique_mac_arms_routed.csv"),
                     ("2wiki", "2wiki_arms_routed.csv"),
                     ("musique, fit on explore, scored on confirm", "arms_foldsplit/musique_mac_arms_routed.csv")):
        rs = R.rows(name)
        best = max(rs, key=lambda r: float(r["gain"]))
        if best.get("gain_lo"):
            spread = f"{ci(best['gain_lo'], best['gain_hi'])} (paired bootstrap over questions)"
            check(float(best["gain_lo"]) <= 0, f"{name}: no routed row's interval clears zero")
        else:
            spread = (f"+- {f3(best['gain_sd'])} sd over {best['n_splits']} half-splits, no test in this table"
                      if int(best["n_splits"]) > 1 else "(one split, no test in this table)")
        rows.append([f"1 routing, {ds}", "which retriever per question, replayed arms",
                     f"best single arm {f3(best['best_single'])}, oracle {f3(best['oracle'])}",
                     f"largest of {len(rs)} routed rows ({best['stage']}): {sd(best['gain'])} {spread}",
                     f"`results/{name}`"])
    fs = R.rows("arms_foldsplit/musique_mac_arms_routed.csv")
    check(max(float(r["gain"]) for r in fs) < 0.01, "musique's fold split: the largest routed row is under a point")
    # 2. deepening: retrieving twice as deep moves the evidence, not the answers
    a, b = "hybrid_ircot_hotpot_confirm_qa.csv", "hybrid_ircot_k20_hotpot_confirm_qa.csv"
    n, ma, mb, d, lo, hi, oa, ob, p = paired_runs(R, a, b, "retrieval_correct")
    n2, ea, eb, d2, lo2, hi2, oa2, ob2, p2 = paired_runs(R, a, b, "em")
    check(lo > 0 and lo2 <= 0 <= hi2, "k=20 moves retrieval_correct and not EM on hotpot confirm")
    rows.append(["2 deepening, hotpot", "the answer side of deepening: ircot k=20 against k=10, confirm",
                 f"all gold {f3(ma)} -> {f3(mb)}, {sd(d)} {ci(lo, hi)}",
                 f"EM {f3(ea)} -> {f3(eb)}, {sd(d2)} {ci(lo2, hi2)}, {oa2} / {ob2}, p {pv(p2)}",
                 f"`{b}` against `{a}` (paired here)"])
    # 3. reader cuts
    name = "reader_ctx_hotpot_confirm_paired.csv"
    for arm in ("gold", "rerank3", "rerank5", "learned3"):
        r = R.row(name, subset="all", arm=arm)
        rows.append(["3 reader cut, hotpot", f"k=20 context cut to {arm}, confirm (n {r['n']})",
                     f"full context EM {f3(r['em_full'])}",
                     f"{sd(r['diff'])} {ci(r['ci_lo'], r['ci_hi'])}, Holm p {pv(r['holm_p'])}", f"`{name}`"])
    check(all(float(R.row(name, subset="all", arm=a)["diff"]) < 0 for a in ("rerank3", "rerank5", "learned3")),
          "no non-oracle cut is above the full context")
    # 4-5. the agent's experience memory, versions 1 and 2
    for gate, name in (("4 agent memory v1", "orchestrator_mem_hotpot_explore_paired.csv"),
                       ("5 agent memory v2", "orchestrator_mem2_hotpot_explore_paired.csv")):
        for r in R.rows(name):
            rows.append([gate, f"{r['arm']} memory on the main agent, explore (n {r['n']})",
                         f"no memory EM {f3(r['em_none'])}",
                         f"{sd(r['d_em'])} {ci(r['d_em_lo'], r['d_em_hi'])}, {r['only_none']} / {r['only_arm']}, "
                         f"p {pv(r['p'])}", f"`{name}`"])
        check(all(float(r["d_em_lo"]) <= 0 for r in R.rows(name)), f"{name}: no arm's interval is above zero")
    name = "agent_memory/build_summary2.csv"
    for part in ("heldout_subagent", "heldout_planner"):
        r = R.row(name, store="hotpot_train_region2", part=part)
        rows.append(["5 agent memory v2", f"region build, {part.split('_')[1]} steps shown a lesson vs held out",
                     f"success {f3(r['ok_shown'])} (n {r['n_shown']}) vs {f3(r['ok_held'])} (n {r['n_held']})",
                     f"{sd(r['diff'])} {ci(r['diff_lo'], r['diff_hi'])}", f"`results/{name}`"])
        check(float(r["diff_lo"]) <= 0, f"{name} {part}: showing a lesson is not above holding it out")
    return table(["gate", "what was tested", "reference", "difference [95% CI]", "file"], rows)


def agent_tables(R):
    rows = []
    r = R.row("agent_dev_hotpot_explore_paired.csv", base="hybrid_ircot_hotpot_dev", arm="orchestrator_hotpot_explore")
    rows.append(["4 Nov main agent vs ircot", "explore", r["n"], f"{f3(r['em_base'])} -> {f3(r['em_arm'])}",
                 f"{sd(r['d_em'])} {ci(r['d_em_lo'], r['d_em_hi'])}", f"{r['lost']} / {r['won']}", pv(r["p"]),
                 f"{float(r['gen_calls_base']):.1f} -> {float(r['gen_calls_arm']):.1f}",
                 "`agent_dev_hotpot_explore_paired.csv`"])
    name = "agent_dev4_both_hotpot_pooled_paired.csv"
    for rr in R.rows(name):
        if rr["base"].startswith("orchestrator_guard_wide_unsup_hotpot"):
            rows.append(["round 4 agent vs round 3 agent", "explore + train_hard", rr["n"],
                         f"{f3(rr['em_base'])} -> {f3(rr['em_arm'])}", f"{sd(rr['d_em'])} {ci(rr['d_em_lo'], rr['d_em_hi'])}",
                         f"{rr['lost']} / {rr['won']}", pv(rr["p"]),
                         f"{float(rr['gen_calls_base']):.1f} -> {float(rr['gen_calls_arm']):.1f}", f"`{name}`"])
    name = "agent_dev4_vs_ircot_hotpot_pooled_paired.csv"
    for rr in R.rows(name):
        which = "ircot G+titles+B6 (the confirmation's ircot)" if "titles" in rr["base"] else "ircot G+B6 (same answer step)"
        rows.append([f"round 4 agent vs {which}", "explore + train_hard", rr["n"],
                     f"{f3(rr['em_base'])} -> {f3(rr['em_arm'])}", f"{sd(rr['d_em'])} {ci(rr['d_em_lo'], rr['d_em_hi'])}",
                     f"{rr['lost']} / {rr['won']}", pv(rr["p"]),
                     f"{float(rr['gen_calls_base']):.1f} -> {float(rr['gen_calls_arm']):.1f}", f"`{name}`"])
    rows += dev6_rows(R)
    paired = table(["comparison", "folds", "n", "EM", "diff [95% CI]", "lost / won", "p", "calls", "file"], rows)
    lrows = []
    for fold in ("explore", "train_hard"):
        for agent, name, run in (
                ("round 4", f"agent_dev4_both_hotpot_{fold}_losses.csv", f"{A4}_{fold}"),
                ("with B10 and B11", f"agent_dev6_hotpot_{fold}_losses.csv", f"{A6}_{fold}")):
            r = R.row(name, run=run)
            parts = [int(r[c]) for c in ("in_context", "dropped", "not_retrieved", "yesno_gold")]
            check(sum(parts) == int(r["wrong"]), f"{name}: the places add up to the wrong answers")
            lrows.append([agent, fold, r["n"], f3(r["em"]), r["wrong"], *parts, f"{float(r['gen_calls']):.1f}",
                          f"`{name}`"])
    losses = table(["agent", "fold", "n", "EM", "wrong", "string read", "retrieved, not kept", "never retrieved",
                    "yes/no gold", "calls", "file"], lrows)
    return paired, losses


def dev6_rows(R):
    """Rounds 5 and 6 on hotpot (B11 alone, then B10 with B11), pooled over
    explore and train_hard, against the round 4 agent and against ircot with
    and without B11; each pair as its file has it."""
    both = lambda run: f"{run}_explore+{run}_train_hard"  # noqa: E731
    rows = []
    name = "agent_dev6_hotpot_pooled_paired.csv"
    for what, arm in (("agent with B11 vs round 4 agent", A5), ("agent with B10 and B11 vs round 4 agent", A6)):
        r = R.row(name, base=both(A4), arm=both(arm))
        rows.append((what, r, name))
    name = "ircot_dev6_hotpot_pooled_paired.csv"
    for what, base, arm in (("ircot with B11 vs ircot G+titles+B6", IT_, ITC),
                            ("agent with B10 and B11 vs ircot G+titles+B6", IT_, A6),
                            ("agent with B10 and B11 vs ircot with B11", ITC, A6)):
        r = R.row(name, base=both(base), arm=both(arm))
        rows.append((what, r, name))
    d = {what: r for what, r, _ in rows}
    r = d["ircot with B11 vs ircot G+titles+B6"]
    check(float(r["d_em_lo"]) <= 0 <= float(r["d_em_hi"]), "hotpot: B11 leaves ircot level")
    r = d["agent with B10 and B11 vs round 4 agent"]
    check(0 < float(r["d_em_lo"]) and float(r["d_em"]) < 0.03, "hotpot: B10 and B11 add under three points")
    for what in ("agent with B10 and B11 vs ircot G+titles+B6", "agent with B10 and B11 vs ircot with B11"):
        check(float(d[what]["d_em_lo"]) > 0, f"hotpot: {what} clears zero")
    return [[what, "explore + train_hard", r["n"], f"{f3(r['em_base'])} -> {f3(r['em_arm'])}",
             f"{sd(r['d_em'])} {ci(r['d_em_lo'], r['d_em_hi'])}", f"{r['lost']} / {r['won']}", pv(r["p"]),
             calls(r), f"`{name}`"] for what, r, name in rows]


# The runs of preregistration 3, by its names.
A4 = "orchestrator_guard_wide_unsup_keepans_thin_hotpot"
A0 = "orchestrator_hotpot"
IT = "hybrid_ircot_guard_titles_unsup_hotpot"
IB6 = "hybrid_ircot_guard_unsup_hotpot"
IG = "hybrid_ircot_guard_hotpot"
I = "hybrid_ircot_hotpot"
CONFIRM_FOLDS = ("confirm", "confirm2")
# Rounds 5 and 6 (exploration only): B11 alone, B10 with B11, ircot with B11.
A5 = "orchestrator_guard_wide_unsup_keepans_thin_compare_hotpot"
A6 = "orchestrator_guard_wide_unsup_keepans_thin_replan_compare_hotpot"
IT_ = "hybrid_ircot_guard_titles_unsup_hotpot"
ITC = "hybrid_ircot_guard_titles_unsup_compare_hotpot"


def pooled(run):
    return "+".join(f"{run}_{f}" for f in CONFIRM_FOLDS)


def pooled_column(R, run, col):
    """One run's per-question column over both confirmation folds."""
    out = {}
    for fold in CONFIRM_FOLDS:
        part = qa_column(R, f"{run}_{fold}_qa.csv", col)
        check(not set(part) & set(out), f"{run}: the two confirmation folds share no id")
        out.update(part)
    return out


def exact_p(R, base, arm):
    """Exact McNemar p of arm against base on EM, pooled over both folds,
    with the lost / won counts it rests on."""
    xa, xb = pooled_column(R, base, "em"), pooled_column(R, arm, "em")
    check(set(xa) == set(xb), f"{base} and {arm} answer the same ids")
    ids = sorted(xa)
    lost, won, p = mcnemar([int(xa[i]) for i in ids], [int(xb[i]) for i in ids])
    return len(ids), lost, won, p


def calls(r):
    return f"{float(r['gen_calls_base']):.1f} -> {float(r['gen_calls_arm']):.1f}"


def agent_confirm_tables(R):
    """Preregistration 3: the three tests, P1 by fold and by question type,
    the descriptive rows, and where the wrong answers are."""
    name = "agent_confirm_hotpot_pooled_paired.csv"
    tests = (("P1", "round 4 agent vs ircot G+titles+B6 (IT)", IT, A4),
             ("P2", "round 4 agent vs ircot G+B6, its answer step (IB6)", IB6, A4),
             ("P3", "round 4 agent vs the 4 Nov agent (A0)", A0, A4))
    got = {}
    for key, what, base, arm in tests:
        r = R.row(name, base=pooled(base), arm=pooled(arm))
        n, lost, won, p = exact_p(R, base, arm)
        check((n, lost, won) == (int(r["n"]), int(r["lost"]), int(r["won"])),
              f"{key}: the per-question files give the scoring file's n and lost / won")
        check(abs(p - float(r["p"])) < 1e-3, f"{key}: the exact p matches the scoring file")
        got[key] = (what, r, p)
    adj = dict(zip(("P2", "P3"), holm([got["P2"][2], got["P3"][2]])))
    rows = []
    for key in ("P1", "P2", "P3"):
        what, r, p = got[key]
        pval = f"p {pv(p)}" if key == "P1" else f"Holm p {pv(adj[key])}"
        rows.append([key, what, r["n"], f"{f3(r['em_base'])} -> {f3(r['em_arm'])}",
                     f"{sd(r['d_em'])} {ci(r['d_em_lo'], r['d_em_hi'])}", f"{r['lost']} / {r['won']}", pval,
                     f"{sd(r['d_f1'])} {ci(r['d_f1_lo'], r['d_f1_hi'])}", calls(r)])
    p1 = got["P1"][1]
    check(float(p1["d_em_lo"]) > 0 and got["P1"][2] < 0.05, "P1 passes: the CI excludes 0 and p < 0.05")
    check(all(float(got[k][1]["d_em_lo"]) > 0 and adj[k] < 0.05 for k in ("P2", "P3")),
          "P2 and P3 pass under Holm")
    check(float(p1["d_f1_lo"]) <= 0 <= float(p1["d_f1_hi"]), "P1 on F1 does not separate")
    check(float(p1["d_em_lo"]) < 0.01, "P1's interval starts under a point")
    p2 = got["P2"][1]
    check(0.55 < 1 - float(p1["d_em"]) / float(p2["d_em"]) < 0.75,
          "about two thirds of P2's lead is the gap between IB6 and IT")
    check(2.5 < float(p1["gen_calls_arm"]) / float(p1["gen_calls_base"]) < 3.0,
          "the agent makes about 2.7 times ircot's calls")
    primary = table(["test", "comparison", "n", "EM", "diff [95% CI]", "lost / won", "p", "F1 diff [95% CI]",
                     "calls"], rows)

    # P1 apart: each thousand, and bridge against comparison
    srows = []
    for fold in CONFIRM_FOLDS:
        fname = f"agent_confirm_hotpot_{fold}_paired.csv"
        r = R.row(fname, base=f"{IT}_{fold}", arm=f"{A4}_{fold}")
        srows.append([f"hotpot_{fold}", r["n"], f"{f3(r['em_base'])} -> {f3(r['em_arm'])}",
                      f"{sd(r['d_em'])} {ci(r['d_em_lo'], r['d_em_hi'])}", f"{r['lost']} / {r['won']}",
                      pv(r["p"]), f"`{fname}`"])
    first = R.row("agent_confirm_hotpot_confirm_paired.csv", base=f"{IT}_confirm", arm=f"{A4}_confirm")
    second = R.row("agent_confirm_hotpot_confirm2_paired.csv", base=f"{IT}_confirm2", arm=f"{A4}_confirm2")
    check(float(first["d_em_lo"]) > 0 and float(second["d_em_lo"]) <= 0 <= float(second["d_em_hi"]),
          "P1 clears zero on hotpot_confirm and not on hotpot_confirm2")
    for qt in ("bridge", "comparison"):
        srows.append([f"{qt} questions, both", p1[f"n_{qt}"], "",
                      f"{sd(p1[f'd_em_{qt}'])} {ci(p1[f'd_em_{qt}_lo'], p1[f'd_em_{qt}_hi'])}", "",
                      pv(p1[f"p_{qt}"]), f"`{name}`"])
    check(float(p1["d_em_bridge_lo"]) > 0 >= float(p1["d_em_comparison_lo"]),
          "P1 is on bridge questions; comparison does not separate")
    split = table(["P1, part", "n", "EM", "diff [95% CI]", "lost / won", "p", "file"], srows)

    drows = []
    for what, base, arm in (("4 Nov agent vs ircot as first run (A0 vs I)", I, A0),
                            ("ircot: titles and B6 vs the guard alone (IT vs IG)", IG, IT),
                            ("ircot: B6 alone vs the guard alone (IB6 vs IG)", IG, IB6)):
        r = R.row(name, base=pooled(base), arm=pooled(arm))
        drows.append([what, r["n"], f"{f3(r['em_base'])} -> {f3(r['em_arm'])}",
                      f"{sd(r['d_em'])} {ci(r['d_em_lo'], r['d_em_hi'])}", f"{r['lost']} / {r['won']}",
                      pv(r["p"]), calls(r)])
    desc = table(["descriptive, both folds", "n", "EM", "diff [95% CI]", "lost / won", "p", "calls"], drows)

    lrows = []
    for fold in CONFIRM_FOLDS:
        fname = f"agent_confirm_hotpot_{fold}_losses.csv"
        for who, run in (("round 4 agent", A4), ("4 Nov agent", A0)):
            r = R.row(fname, run=f"{run}_{fold}")
            parts = [int(r[c]) for c in ("in_context", "dropped", "not_retrieved", "yesno_gold")]
            check(sum(parts) == int(r["wrong"]), f"{fname}: the places add up to the wrong answers")
            lrows.append([f"hotpot_{fold}", who, r["n"], f3(r["em"]), r["wrong"], *parts, r["reply_yesno"],
                          f"{float(r['gen_calls']):.1f}", f"`{fname}`"])
    losses = table(["fold", "run", "n", "EM", "wrong", "string read", "retrieved, not kept", "never retrieved",
                    "yes/no gold", "yes/no reply, span gold", "calls", "file"], lrows)
    return primary, split, desc, losses


# The runs of preregistration 4: ircot voted over its greedy chain and two
# chains sampled at temperature 0.7, and each sampled chain alone.
V3 = "hybrid_ircot_guard_titles_unsup_vote3_hotpot"
S1 = "hybrid_ircot_guard_titles_unsup_t07s1_hotpot"
S2 = "hybrid_ircot_guard_titles_unsup_t07s2_hotpot"


def answers(R, name):
    """A run's predicted answers in id order."""
    return [r["answer_pred"] for r in sorted(R.rows(name), key=lambda r: r["id"])]


def vote_agreement(R):
    """EM of the vote and of the agent where the three chains give one answer
    and where they do not, from the vote's n_answers column, pooled over both
    confirmation folds: {agree: (n, em vote, em agent, lost, won)}."""
    agree, agent, vote = {}, pooled_column(R, A4, "em"), {}
    for fold in CONFIRM_FOLDS:
        for r in R.rows(f"{V3}_{fold}_qa.csv"):
            agree[r["id"]] = int(r["n_answers"]) == 1
            vote[r["id"]] = float(r["em"])
    check(set(agree) == set(agent), "the vote and the agent answer the same ids")
    out = {}
    for side in (True, False):
        ids = [i for i in agree if agree[i] == side]
        lost = sum(vote[i] > agent[i] for i in ids)
        won = sum(agent[i] > vote[i] for i in ids)
        out[side] = (len(ids), sum(vote[i] for i in ids) / len(ids), sum(agent[i] for i in ids) / len(ids),
                     lost, won)
    return out


def agent_calls_tables(R):
    """Preregistration 4: M1 (the round 4 agent against ircot voted over three
    chains, at about the same number of calls), by fold, the vote and each
    sampled chain against the greedy ircot, and EM by whether the chains
    agree."""
    name = "agent_calls_hotpot_pooled_paired.csv"
    m1 = R.row(name, base=pooled(V3), arm=pooled(A4))
    n, lost, won, p = exact_p(R, V3, A4)
    check((n, lost, won) == (int(m1["n"]), int(m1["lost"]), int(m1["won"])),
          "M1: the per-question files give the scoring file's n and lost / won")
    check(abs(p - float(m1["p"])) < 1e-3, "M1: the exact p matches the scoring file")
    check(float(m1["d_em_lo"]) > 0 and p < 0.05, "M1 holds: the CI excludes 0 and p < 0.05")
    check(float(m1["d_em_lo"]) < 0.005, "M1's interval starts under half a point")
    check(float(m1["gen_calls_arm"]) < float(m1["gen_calls_base"]), "the agent makes fewer calls than the vote")
    check(float(m1["d_f1_lo"]) <= 0 <= float(m1["d_f1_hi"]), "M1 on F1 does not separate")
    rows = [["M1", "round 4 agent vs ircot voted over three chains (V3)", m1["n"],
             f"{f3(m1['em_base'])} -> {f3(m1['em_arm'])}", f"{sd(m1['d_em'])} {ci(m1['d_em_lo'], m1['d_em_hi'])}",
             f"{m1['lost']} / {m1['won']}", f"p {pv(p)}", f"{sd(m1['d_f1'])} {ci(m1['d_f1_lo'], m1['d_f1_hi'])}",
             calls(m1), f"`{name}`"]]
    by_fold = {}
    for fold in CONFIRM_FOLDS:
        fname = f"agent_calls_hotpot_{fold}_paired.csv"
        r = by_fold[fold] = R.row(fname, base=f"{V3}_{fold}", arm=f"{A4}_{fold}")
        rows.append([f"M1, hotpot_{fold}", "", r["n"], f"{f3(r['em_base'])} -> {f3(r['em_arm'])}",
                     f"{sd(r['d_em'])} {ci(r['d_em_lo'], r['d_em_hi'])}", f"{r['lost']} / {r['won']}",
                     f"p {pv(r['p'])}", f"{sd(r['d_f1'])} {ci(r['d_f1_lo'], r['d_f1_hi'])}", calls(r), f"`{fname}`"])
    check(float(by_fold["confirm"]["d_em_lo"]) > 0
          and float(by_fold["confirm2"]["d_em_lo"]) <= 0 <= float(by_fold["confirm2"]["d_em_hi"]),
          "M1 clears zero on hotpot_confirm and not on hotpot_confirm2")
    for qt in ("bridge", "comparison"):
        rows.append([f"M1, {qt} questions", "", m1[f"n_{qt}"], "",
                     f"{sd(m1[f'd_em_{qt}'])} {ci(m1[f'd_em_{qt}_lo'], m1[f'd_em_{qt}_hi'])}", "",
                     f"p {pv(m1[f'p_{qt}'])}", "", "", f"`{name}`"])
    check(float(m1["d_em_bridge_lo"]) > 0 >= float(m1["d_em_comparison_lo"]),
          "M1 is on bridge questions; comparison does not separate")
    for what, arm in (("the vote (V3) vs ircot's greedy chain (IT)", V3), ("sampled chain, seed 1, vs IT", S1),
                      ("sampled chain, seed 2, vs IT", S2)):
        r = R.row(name, base=pooled(IT), arm=pooled(arm))
        rows.append([what, "descriptive", r["n"], f"{f3(r['em_base'])} -> {f3(r['em_arm'])}",
                     f"{sd(r['d_em'])} {ci(r['d_em_lo'], r['d_em_hi'])}", f"{r['lost']} / {r['won']}",
                     f"p {pv(r['p'])}", f"{sd(r['d_f1'])} {ci(r['d_f1_lo'], r['d_f1_hi'])}", calls(r), f"`{name}`"])
    same = sum(a == b for fold in CONFIRM_FOLDS
               for a, b in zip(*(answers(R, f"{run}_{fold}_qa.csv") for run in (IT, V3))))
    check(same > 0.95 * int(m1["n"]), "the vote gives the greedy chain's answer on nearly every question")
    vote = R.row(name, base=pooled(IT), arm=pooled(V3))
    check(float(vote["d_em_lo"]) <= 0 <= float(vote["d_em_hi"]) and abs(float(vote["d_em"])) < 0.005,
          "the vote is level with the greedy chain")
    main = table(["test", "comparison", "n", "EM", "diff [95% CI]", "lost / won", "p", "F1 diff [95% CI]",
                  "calls", "file"], rows)

    ag = vote_agreement(R)
    arows = []
    for side, what in ((True, "the three chains give one answer"), (False, "they do not")):
        k, e_vote, e_agent, lo_, wo_ = ag[side]
        arows.append([what, k, f3(e_vote), f3(e_agent), f"{lo_} / {wo_}"])
    check(ag[True][0] + ag[False][0] == int(m1["n"]), "the agreement split covers every question")
    check(sum(ag[s][3] for s in ag) == int(m1["lost"]) and sum(ag[s][4] for s in ag) == int(m1["won"]),
          "the agreement split's lost / won add up to M1's")
    check(abs(ag[True][2] - ag[True][1]) < 0.02 and ag[False][2] - ag[False][1] > 0.1,
          "level where the chains agree, ahead where they do not")
    agreement = table(["questions", "n", "EM, V3", "EM, agent", "lost / won"], arows)
    return main, agreement


def beyond_hotpot_table(R):
    """N1 (the frozen agent against the confirmation's ircot on musique and
    2wiki explore, Holm over the two) and 2wiki's rounds 5 and 6, all on
    exploration folds."""
    rows, ps = [], {}
    for ds in ("musique", "2wiki"):
        name = f"n1_{ds}_explore_paired.csv"
        r = R.row(name, base=f"hybrid_ircot_guard_titles_unsup_{ds}_explore",
                  arm=f"orchestrator_guard_wide_unsup_keepans_thin_{ds}_explore")
        ps[ds] = (r, name)
    adj = dict(zip(ps, holm([float(ps[ds][0]["p"]) for ds in ps])))
    for ds, (r, name) in ps.items():
        rows.append([f"round 4 agent vs ircot G+titles+B6 (N1)", f"{ds}_explore", r["n"],
                     f"{f3(r['em_base'])} -> {f3(r['em_arm'])}", f"{sd(r['d_em'])} {ci(r['d_em_lo'], r['d_em_hi'])}",
                     f"{r['lost']} / {r['won']}", f"Holm p {pv(adj[ds])}", calls(r), f"`{name}`"])
    check(float(ps["musique"][0]["d_em_lo"]) > 0 and adj["musique"] < 0.05, "N1 holds on musique")
    w = ps["2wiki"][0]
    check(float(w["d_em_lo"]) <= 0 <= float(w["d_em_hi"]), "N1 on 2wiki: the interval holds 0")
    name = "ircot_dev6_2wiki_explore_paired.csv"
    for what, base, arm in (("ircot with B11 vs ircot", "hybrid_ircot_guard_titles_unsup_2wiki_explore",
                             "hybrid_ircot_guard_titles_unsup_compare_2wiki_explore"),
                            ("agent with B10 and B11 vs ircot with B11",
                             "hybrid_ircot_guard_titles_unsup_compare_2wiki_explore",
                             "orchestrator_guard_wide_unsup_keepans_thin_replan_compare_2wiki_explore")):
        r = R.row(name, base=base, arm=arm)
        rows.append([what, "2wiki_explore", r["n"], f"{f3(r['em_base'])} -> {f3(r['em_arm'])}",
                     f"{sd(r['d_em'])} {ci(r['d_em_lo'], r['d_em_hi'])}", f"{r['lost']} / {r['won']}",
                     f"p {pv(r['p'])}", calls(r), f"`{name}`"])
    name = "agent_dev6_2wiki_explore_paired.csv"
    r = R.row(name, base="orchestrator_guard_wide_unsup_keepans_thin_2wiki_explore",
              arm="orchestrator_guard_wide_unsup_keepans_thin_replan_compare_2wiki_explore")
    rows.append(["agent with B10 and B11 vs the round 4 agent", "2wiki_explore", r["n"],
                 f"{f3(r['em_base'])} -> {f3(r['em_arm'])}", f"{sd(r['d_em'])} {ci(r['d_em_lo'], r['d_em_hi'])}",
                 f"{r['lost']} / {r['won']}", f"p {pv(r['p'])}", calls(r), f"`{name}`"])
    return table(["comparison", "fold", "n", "EM", "diff [95% CI]", "lost / won", "p", "calls", "file"], rows)


def share(r, side):
    return (f"{r[side + '_k']}/{r[side + '_n']} {f3(r[side + '_share'])} "
            f"[{f3(r[side + '_lo'])}, {f3(r[side + '_hi'])}]")


def agent_heldout_tables(R):
    """The trace counts read after the confirmation landed: the same counts
    on explore and on the 2000 held-out questions, the bridge questions by
    plan shape, and the held-out comparison questions by kind. Descriptive:
    none of these was a preregistered test."""
    name = "agent_heldout_hotpot_shares.csv"
    rows = []
    picks = (("place", "in_context", "string read, of wrong"),
             ("place", "dropped", "retrieved, not kept, of wrong"),
             ("place", "not_retrieved", "never retrieved, of wrong"),
             ("read", "not_credited", "the gold in another form or a span of it, of string read"),
             ("read", "nowhere", "a reply in no retrieved sentence, of string read"),
             ("drop", "last", "decided at the last lookup's keep step, of dropped"),
             ("drop", "asked_other", "that lookup asked about something else, of dropped"),
             ("lookup", "sub_gold", "some lookup came back with the gold, of wrong"))
    outside = []
    for sec, item, what in picks:
        r = R.row(name, section=sec, item=item)
        rows.append([what, share(r, "explore"), share(r, "heldout"),
                     f"{sd(r['diff'])} {ci(r['diff_lo'], r['diff_hi'])}"])
        if float(r["diff_lo"]) > 0 or float(r["diff_hi"]) < 0:
            outside.append(item)
    check(outside == ["nowhere"], "of these counts only the reply in no retrieved sentence moves held out")
    places = table(["count (round 4 agent)", "explore, n=500", "held out, n=2000", "held out - explore [95% CI]"],
                   rows)

    miss = {r["shape"]: r for r in R.rows("agent_misses_hotpot_heldout_shape.csv") if r["qtype"] == "bridge"}
    srows = []
    for shape, what in (("one", "one lookup"), ("parallel", "parallel lookups"), ("chain", "a chain (#k)")):
        r = R.row(name, section="shape", item=shape)
        m = miss[shape]
        check(int(m["n"]) == int(r["heldout_n"]), f"{shape}: the two held-out files count the same plans")
        srows.append([what, share(r, "explore"), share(r, "heldout"),
                      f"{m['never']}/{m['n']} {f3(int(m['never']) / int(m['n']))}",
                      f"{int(m['wrong']) - int(m['never'])}/{m['n']} "
                      f"{f3((int(m['wrong']) - int(m['never'])) / int(m['n']))}"])
    one, chain = miss["one"], miss["chain"]
    rest = lambda m: (int(m["wrong"]) - int(m["never"])) / int(m["n"])
    check(int(one["never"]) / int(one["n"]) - int(chain["never"]) / int(chain["n"]) > 0.1
          and abs(rest(one) - rest(chain)) < 0.02,
          "held out, the one-lookup gap is in the never-retrieved answers and level elsewhere")
    check(int(one["other_gold_all"]) == int(one["located"]), "the first hop was found in every located one-lookup miss")
    check(int(one["named_never"]) + int(one["named_answer_only"]) > 0.8 * int(one["located"]),
          "for most located one-lookup misses no lookup or search named the answer's paragraph")
    held = {s: float(R.row(name, section="shape", item=s)["heldout_share"]) for s in ("one", "parallel", "chain")}
    check(min(held, key=held.get) == "one", "held out, one-lookup bridge plans have the lowest EM")
    shapes = table(["bridge plan", "EM, explore", "EM, held out", "never retrieved, held out",
                    "other wrong, held out"], srows)

    crows = []
    kinds = "agent_comparisons_hotpot_heldout_kinds.csv"
    for kind, what in (("yesno", "yes / no"), ("named", "the gold is a compared thing named in the question"),
                       ("long", "the gold is a compared thing written out in full"), ("other", "another attribute")):
        a = R.row(kinds, kind=kind, run="agent")
        r = R.row(kinds, kind=kind, run="it")
        check(float(r["d_em_lo"]) <= 0 <= float(r["d_em_hi"]), f"comparison {kind}: agent and IT are level")
        # d_em, won and lost are the agent's, against the run on the row
        check(abs(float(a["em"]) - float(r["em"]) - float(r["d_em"])) < 1e-3, f"comparison {kind}: d_em is agent - IT")
        crows.append([what, a["n"], f"{f3(r['em'])} -> {f3(a['em'])}",
                      f"{sd(r['d_em']) if float(r['d_em']) else '0.000'} {ci(r['d_em_lo'], r['d_em_hi'])}",
                      f"{r['lost']} / {r['won']}", pv(r["p"]), f"{f3(a['paras2_share'])} / {f3(r['paras2_share'])}"])
    check(all(float(R.row(kinds, kind="long", run=x)["em"]) < 0.1 for x in ("agent", "it")),
          "the long comparison kind is a floor for both runs")
    comps = table(["comparison kind", "n", "EM, IT -> agent", "diff [95% CI]", "lost / won", "p",
                   "both gold paragraphs read, agent / IT"], crows)
    return places, shapes, comps


PLACES = (("in_context", "string read"), ("dropped", "retrieved, not kept"),
          ("not_retrieved", "never retrieved"), ("yesno_gold", "yes/no gold"))


def agent_place_tables(R):
    """Where the confirmation's paired totals were won and lost, by the place
    the losing side lost each answer (10 Dec), and what each side read where
    P1 is decided in the read (11 Dec). Descriptive, read after the tests."""
    name = "agent_moves_confirm_hotpot_by_place.csv"
    pooled_name = "agent_confirm_hotpot_pooled_paired.csv"
    pairs = (("p1_heldout", "P1, held out", IT, A4), ("p2_heldout", "P2, held out", IB6, A4),
             ("p3_heldout", "P3, held out", A0, A4), ("a0_vs_ircot_heldout", "4 Nov agent vs ircot, held out", I, A0),
             ("p1_explore", "P1, explore", None, None))
    rows, by = [], {}
    for pair, what, base, arm in pairs:
        r = R.row(name, pair=pair, qtype="all")
        by[pair] = r
        won, lost = int(r["won"]), int(r["lost"])
        check(won == sum(int(r[f"won_{p}"]) for p, _ in PLACES)
              and lost == sum(int(r[f"lost_{p}"]) for p, _ in PLACES), f"{pair}: the places add up to won and lost")
        if base:
            t = R.row(pooled_name, base=pooled(base), arm=pooled(arm))
            check((lost, won) == (int(t["lost"]), int(t["won"])), f"{pair}: won and lost equal the paired total's")
        cells = [f"{r[f'won_{p}']} / {r[f'lost_{p}']} ({int(r[f'won_{p}']) - int(r[f'lost_{p}']):+d})"
                 for p, _ in PLACES]
        rows.append([what, r["n"], f"{won} / {lost}", f"{won - lost:+d}", *cells])
    p1, p3 = by["p1_heldout"], by["p3_heldout"]
    net = lambda r, p: int(r[f"won_{p}"]) - int(r[f"lost_{p}"])
    check(max((p for p, _ in PLACES), key=lambda p: net(p1, p)) == "in_context" and net(p1, "dropped") < 0
          and net(p1, "in_context") > 0.5 * int(p1["net"]) and -net(p1, "dropped") > 0.3 * net(p1, "in_context"),
          "P1's lead is in the read, and dropped pays back a good part of it")
    check(all(int(by[k]["won_dropped"]) == 0 for k in ("p1_heldout", "p2_heldout", "a0_vs_ircot_heldout")),
          "against ircot the agent never wins from dropped")
    check(net(p3, "dropped") > 0 and net(p3, "in_context") > 0 and int(p3["lost"]) < 0.3 * int(p3["won"]),
          "rounds 1 to 4 take from dropped and the read and lose little")
    check(-net(p1, "dropped") < -net(by["a0_vs_ircot_heldout"], "dropped"),
          "the round 4 agent pays less to dropped against its ircot than the 4 Nov agent did")
    places = table(["pair (arm against base)", "n", "won / lost", "net"]
                   + [f"{w}: won / lost (net)" for _, w in PLACES], rows)

    grows = []
    cover = {}
    for fold, n_fold in (("heldout", "held out"), ("explore", "explore")):
        gname = f"agent_against_p1_hotpot_{fold}_groups.csv"
        bp = by[f"p1_{fold}"]
        for group, what in (("lost", "agent wrong, ircot right"), ("won", "agent right, ircot wrong"),
                            ("both_wrong", "both wrong"), ("both_right", "both right")):
            g = R.row(gname, group=group, qtype="all")
            n = int(g["n"])
            if group == "lost":
                check(n == int(bp["lost_in_context"]), f"{fold}: the lost group is by_place's lost in the read")
            if group == "won":
                check(n == int(bp["won_in_context"]), f"{fold}: the won group is by_place's won in the read")
            k = int(g["arm_gold_sents"])
            cover[(fold, group)] = (k, n)
            grows.append([n_fold, what, n, f"{float(g['arm_sents']):.1f} / {float(g['base_sents']):.1f}",
                          f"{k}/{n} {f3(k / n)}", f"{g['base_gold_sents']}/{n} {f3(int(g['base_gold_sents']) / n)}"])
    k1, n1 = cover[("heldout", "both_right")]
    k2, n2 = cover[("heldout", "lost")]
    d, lo, hi = newcombe(k1, n1, k2, n2)
    check(hi < 0, "held out, the agent's read holds every gold sentence less often where it loses than where both are right")
    ke, ne = cover[("explore", "lost")]
    kb, nb = cover[("explore", "both_right")]
    check(abs(ke / ne - kb / nb) < 0.05, "on explore the coverage gap is not there")
    kinds = R.row("agent_against_p1_hotpot_heldout_kind.csv", group="lost", kind="all")
    check(int(kinds["n"]) == n2, "the kinds file counts the same lost questions")
    groups = table(["fold", "group (string read by both)", "n", "sentences read, agent / ircot",
                    "every gold sentence read, agent", "every gold sentence read, ircot"], grows)
    note = textwrap.fill(f"Held out, lost against both right: {sd(d)} {ci(lo, hi)} (Newcombe; different questions). "
            f"Some lookup came back with the gold on {kinds['lookup_right']} of the {n2} lost, and on "
            f"{kinds['reply_in_right_read']} the agent's wrong reply is in a sentence ircot read as well "
            f"(`results/agent_against_p1_hotpot_heldout_kind.csv`).", width=75)
    return places, groups, note


def plots(R):
    want = ["hybrid_ircot_hotpot_confirm_2x2.png", "bm25_hotpot_confirm_2x2.png",
            "hotpot_confirm_decomposition.png", "hybrid_ircot_hotpot_confirm_per_hop.png",
            "hybrid_ircot_musique_confirm_per_hop.png", "pareto.png"]
    have = [w for w in want if R.exists(w)]
    check(len(have) == len(want), "the six plots the draft points at are committed")
    return "\n".join(f"- `results/{w}`" for w in have)


# ------------------------------------------------------------------ the page

TEMPLATE = """# honest-multihop-rag

<!-- Written by scripts/readme_draft.py from committed results files; do not
edit the numbers by hand, re-run the script. README.md is edited separately. -->

How often a multi-hop RAG pipeline gets the answer right without the gold
supporting evidence in front of it, and what that cell is made of. Scope:
retrieval is over each question's own distractor pool (HotpotQA distractor,
MuSiQue, 2WikiMultihopQA), not an open corpus; one generator,
Qwen2.5-7B-Instruct at 4 bits through MLX; every run on one Apple M5 Pro.
Every difference below is paired on identical question ids (exact McNemar and
a paired bootstrap, Holm across the primary tests). The confirmation folds
(n=1000 per dataset, 2000 for the agent on hotpot) were read once, under
criteria written first (`docs/preregistration.md`, `docs/preregistration_2.md`,
`docs/preregistration_3.md`, `docs/preregistration_4.md`). Nothing here is a
new method.

## The cell, on the confirmation folds

"Retrieval correct": every annotated gold sentence was in the context the
reader saw. "Cell": the share of all questions answered right (EM) with
retrieval not correct.

{confirm}

The preregistered tests on hotpot:

{prereg}

Better retrieval roughly halves the cell on hotpot while EM moves by a few
points; EM alone would hide most of the difference.

## What the cell is made of

Each right answer with incomplete evidence is given the first cause that
holds, in this order: the closed-book run on the same question is right too
(parametric); a yes/no question; the gold sentence that holds the answer was
retrieved and some other gold sentence, usually the bridge, was not
(shortcut); every gold paragraph was retrieved but not every gold sentence
(paragraph); some gold was retrieved (partial); none was (none). The last
three together are the unexplained residual (`src/eval/analyze.py`,
`bucket`). Counts, bm25 k=10, confirmation folds:

{decomposition}

Most of the cell is an answer read off the one gold sentence that holds it,
with the hop that should lead there missing from the context; on 2wiki the
closed-book knowledge is about as large a part. The evidence-first order
(shortcut before parametric, `bucket_alt`) is in the same files and keeps
shortcut the largest cause on all three.

## The ablation: what the reader is handed

The same questions answered from controlled contexts: only the gold
sentences, only the gold sentence holding the answer, only the bridge
sentences (gold without the answer), and only distractors.

{interventions}

The answer-bearing sentence alone carries most of what the gold evidence is
worth; the bridge sentences alone are at closed-book level on hotpot and musique and
below it on 2wiki, where the closed-book run knows more of the answers. That is why
completing the evidence moves the cell far more than it moves EM.

## When ircot stops

The stop audit sorts the ircot runs by why the loop ended: the model said it
was done, it repeated a query, or it hit the cap. A stop is premature when
the model stopped itself (done or a repeated query) with the gold not
complete.

{stop}

{stop_note}

## Experience memory: five gates, all closed

The second half of the project asked whether a memory of past retrieval
outcomes can tell when a lesson applies. Each gate had a control fixed before
its run; none was passed, and the confirmation fold was spent only where the
plan said so (D1-D3, C0-C3).

{gates}

The routing rows are the most favourable row of each table, picked after
the fact. On musique every neighbour vote is a point or so above the best
single arm over the half-splits, a spread over resplits of the same
questions and not a test; fit on the exploration fold and scored once on
the confirmation fold the largest row is under a point, and it is not
claimed. Gate 2's policy (deepening 30% of hops, fit on the exploration log and
applied once to the hotpot confirmation log, preregistration 2 D3) is
reported in `docs/plan.md` (Stage 5b) and has no committed table of its
own; the row above is the answer-level side, read from the two runs. The
memory runs on the agent (gates 4 and 5) are exploration only: the
confirmation run was not made for a version that is level on exploration.

## The agent

A main agent that plans lookups and hands each to a subagent that searches,
keeps sentences and answers; the final read is over the kept sentences. It
was changed one measured step at a time against a matched control on the
development folds (`docs/plan.md`, Stage 6b), frozen after four rounds, and
read once on 2000 held-out hotpot questions: hotpot_confirm and the next
thousand dev questions, hotpot_confirm2 (`docs/preregistration_3.md`). P1 is
the one primary test at 0.05; P2 and P3 are Holm-corrected over the two.

On the confirmation folds (`results/agent_confirm_hotpot_pooled_paired.csv`,
with the exact p recomputed from the runs' `_qa.csv` files):

{agent_confirm}

P1, apart:

{agent_split}

The agent answers more questions exactly right than the ircot chosen for it,
by a narrow margin, at about 2.7 times the model calls. The margin is exact
match only (F1 does not separate), it is on bridge questions, and it is
mostly the first thousand: on hotpot_confirm2 alone the two are level. Of its
lead over ircot with the same answer step (P2), about two thirds is what
paragraph titles in ircot's read close (P1). Not shown: a gain on
comparison questions, beyond hotpot, or with another reader; equal compute is
the next test, for one way of spending ircot's calls only.

{agent_desc}

At about the same number of calls (`docs/preregistration_4.md`, written before
its runs, on the same 2000 questions): ircot voted over its greedy chain and
two chains sampled at temperature 0.7, against the same round 4 agent. M1 is
its one test at 0.05; the other rows are descriptive. From
`results/agent_calls_hotpot_{{pooled,confirm,confirm2}}_paired.csv`, with M1's
exact p recomputed from the runs' `_qa.csv` files:

{agent_calls}

M1 holds as narrowly as P1, with fewer calls on the agent's side, again on
exact match only, on bridge questions and mostly in the first thousand. It is
not a second confirmation of P1: the agent and the questions are the same,
and the vote is ircot's greedy answer on nearly every question. The vote buys
ircot nothing. EM by whether the three chains agree (from the vote's
`n_answers` column in `results/hybrid_ircot_guard_titles_unsup_vote3_hotpot_{{confirm,confirm2}}_qa.csv`):

{agent_agreement}

The agent is level where the chains agree and ahead where they do not. That
split is read after the test, and it does not say why the agent leads there.
Other ways of spending ircot's calls are not tested.

Where the wrong answers are, by where the gold string was (an exact
per-sentence string test, so "read" is a lower bound):

{agent_confirm_losses}

Where it loses, read from the same runs' traces after the confirmation
landed (`docs/plan.md`, Stage 6b, "From the traces", 4 to 7 Dec). These are
counts, not tests: none was preregistered, many were read, and some
difference of this size was to be expected among them by chance. Shares are
of the round 4 agent's wrong answers (Wilson intervals; the held-out column
pools hotpot_confirm and hotpot_confirm2; explore and held out are different
questions, so the difference has a Newcombe interval, not a paired one).
From `results/agent_heldout_hotpot_shares.csv`:

{agent_heldout_places}

Held out the wrong answers sit where they sat on explore. The one count that
moves is a final reply written in no retrieved sentence (the plan reads
these by hand: replies the B6 guard sent to a second read, many of them the
gold in a form the text does not write).

Bridge questions by the shape of the plan the agent wrote before any lookup
ran (EM with Wilson intervals from the shares file; never retrieved and the
other wrong answers from `results/agent_misses_hotpot_heldout_shape.csv`):

{agent_heldout_shapes}

Held out, plans of a single lookup are the weakest shape, and the gap to
chains is all in answers never retrieved; outside those the shapes lose
about as often. In every located one-lookup miss the other gold paragraph
was retrieved, and in most of them no lookup, search or question named the
answer's paragraph (at most a lookup's answer did). The
model picks the shape, so this is not what a chain would have done on the
same questions.

The comparison questions held out, by what the gold is, the agent against
ircot G+titles+B6 on the same ids (`results/agent_comparisons_hotpot_heldout_kinds.csv`):

{agent_heldout_comps}

The agent and ircot are level in every kind, and the long kind is a floor
for both under exact match.

Where the confirmation's paired totals were won and lost, by the place the
losing side lost each answer (the same string test; a won answer is placed
where the base lost it, a lost one where the arm lost it;
`results/agent_moves_confirm_hotpot_by_place.csv`, `docs/plan.md`, "From
the traces", 10 Dec). ircot keeps no notebook, so against ircot the agent
can lose to dropped and never win from it:

{agent_places}

The lead over the ircot chosen for it is a better read from a short
notebook, with a part of it paid back in answers retrieved and not kept,
and a smaller retrieval gain from the lookups' own searches on top. Rounds
1 to 4 (P3) take from dropped and the read alike and lose little anywhere.
A place says where an answer was lost, not why the other side got it.

Where P1 is decided in the read, what each side read, for the questions
on which both read a sentence with the gold string
(`results/agent_against_p1_hotpot_{{heldout,explore}}_groups.csv`; "every
gold sentence" is HotpotQA's supporting facts, which a read can do
without):

{agent_groups}

{agent_groups_note}

Held out the agent's read misses a gold sentence more often on the
questions it loses than where both are right; on explore it does not. The
groups are different questions, so this may be harder questions and not
its cause, and it is one of many counts read after the tests.

How it was chosen (development folds: hotpot explore, positions 0-499 of
dev, and train_hard; every number here was chosen on the folds it is
measured on, so these are not results):

{agent_paired}

The last five rows are rounds 5 and 6 (B10 and B11, described below), the
agent as it stands: a point or two over the round 4 agent on the folds both
changes were chosen on, and ahead of ircot with or without B11, which leaves
ircot itself level on hotpot. The agent with B10 and B11 has no confirmation
run; preregistration 4 tested the round 4 agent.

{agent_losses}

Beyond hotpot, exploration only. The round 4 agent and the confirmation's
ircot were run unchanged on 500 exploration questions of musique and of 2wiki
(N1, chains up to four on both sides, Holm over the two datasets), and then
two changes (B10, a second planning step after a one-lookup plan; B11, a
compare read for questions that read as comparisons) were chosen on 2wiki
explore and the two hotpot development folds. Nothing in this table is
confirmed, and the 2wiki rows are on questions the changes were chosen on:

{agent_beyond}

On musique the agent is ahead of ircot on questions neither was tuned on; on
2wiki the first run shows no difference, and the lead there comes with the
changes chosen on it. No musique confirmation run is committed.

## Plots

{plots}

## Reproduce

On the Mac (Apple Silicon, Python 3.12, Metal):

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    scripts/run_all.sh --smoke       # a few questions per stage, into a scratch copy of results/
    scripts/run_all.sh               # everything; the [model] stages take days

Without the model (any machine; reads data/processed and committed results):

    pip install -r requirements-linux-cpu.txt
    scripts/run_all.sh --no-model
    python scripts/readme_draft.py   # this page

2WikiMultihopQA needs `data_ids_april7.zip` (link in the Alab-NII readme)
unzipped into `data/raw/2wiki/`. Pins and what is still to fill from the Mac
are in `docs/pins.md`; `results/manifest.csv` says which command, config and
fold wrote each results file. `notebooks/demo.ipynb` reads the committed
results only.

## Limitations

- Distractor pools, not open retrieval: every pool holds the gold
  paragraphs, so retrieval here is easier than over a corpus, and the cell
  would be measured differently there.
- One generator (a 7B model at 4 bits) on one machine. Nothing says the
  decomposition, the ablation or the agent's margins carry to other models.
- "Retrieval correct" is against the annotated gold sentences, mapped onto
  chunks heuristically (the prepare step reports the facts that failed to
  map; every precision number inherits that error). A right answer read
  from an unannotated but sufficient sentence counts in the cell, and
  nothing here measures how often that happens, so the cell is an upper
  bound on unsupported answers.
- EM against a single gold string undercounts right answers written another
  way. The preregistered H6 reads the cell's share of right answers under
  F1 at 0.5 and under containment as well, within 0.04 of EM's on every
  hotpot and 2wiki run (`results/confirm_prereg.csv`); the agent tables
  report F1 and containment beside EM.
- The memory gates are negative results for the memories as built, on one
  model; they do not show that no memory could help.
- The agent's confirmed margin is narrow (the lower end of its interval is
  under a point), on exact match only, mostly on one of the two thousands, and
  bought with about 2.7 times ircot's model calls. At equal calls it is
  tested against one way of spending them (a vote over sampled chains), on
  the same questions as P1. Its development rows were chosen on the folds
  they are reported on.
- MuSiQue and 2wiki have agent runs on their exploration folds only; 2wiki
  has no ircot run on its confirmation fold.

Author: Yige Li

<!-- files read: {used} -->
"""


def prose_checks(R):
    """The directions the fixed text states, against the files it sits on."""
    h = {r["run"]: r for r in R.rows("hotpot_confirm_decomposition.csv")}
    check(float(h["hybrid_ircot_hotpot_confirm"]["illusion"]) < 0.6 * float(h["bm25_hotpot_confirm"]["illusion"]),
          "ircot roughly halves the hotpot cell")
    w = R.row("2wiki_confirm_decomposition.csv", run="bm25_2wiki_confirm")
    check(abs(int(w["parametric"]) - int(w["shortcut"])) <= 0.2 * int(w["shortcut"]),
          "on 2wiki parametric is about as large as shortcut")
    for ds in ("hotpot", "musique"):
        r = R.row(f"interventions_{ds}_confirm_paired.csv", a="closed_book", b="bridge_only")
        check(float(r["ci_lo"]) <= 0 <= float(r["ci_hi"]), f"{ds}: bridge only is level with closed book")
    r = R.row("interventions_2wiki_confirm_paired.csv", a="closed_book", b="bridge_only")
    check(float(r["ci_hi"]) < 0, "2wiki: bridge only is below closed book")
    for ds in DATASETS:
        r = R.row(f"interventions_{ds}_confirm_paired.csv", a="bridge_only", b="answer_only")
        check(float(r["ci_lo"]) > 0, f"{ds}: the answer sentence alone is far above the bridge alone")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "readme_draft.md"))
    args = ap.parse_args()
    R = Results(args.results)
    prose_checks(R)
    agent_paired, agent_losses = agent_tables(R)
    agent_confirm, agent_split, agent_desc, agent_confirm_losses = agent_confirm_tables(R)
    heldout_places, heldout_shapes, heldout_comps = agent_heldout_tables(R)
    agent_places, agent_groups, agent_groups_note = agent_place_tables(R)
    agent_calls, agent_agreement = agent_calls_tables(R)
    page = TEMPLATE.format(confirm=confirm_tables(R), prereg=prereg_table(R),
                           decomposition=decomposition_table(R), interventions=interventions_table(R),
                           stop=stop_table(R), stop_note=stop_note(R), gates=gates_table(R), agent_paired=agent_paired,
                           agent_confirm=agent_confirm, agent_split=agent_split, agent_desc=agent_desc,
                           agent_confirm_losses=agent_confirm_losses, agent_heldout_places=heldout_places,
                           agent_heldout_shapes=heldout_shapes, agent_heldout_comps=heldout_comps,
                           agent_places=agent_places, agent_groups=agent_groups,
                           agent_groups_note=agent_groups_note, agent_calls=agent_calls,
                           agent_agreement=agent_agreement, agent_beyond=beyond_hotpot_table(R),
                           agent_losses=agent_losses, plots=plots(R), used="")
    page = page.replace("<!-- files read:  -->", "<!-- files read: " + ", ".join(R.used) + " -->")
    Path(args.out).write_text(page)
    print(f"wrote {args.out} from {len(R.used)} results files")


if __name__ == "__main__":
    main()
