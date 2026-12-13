"""How far an arm's lead over a base moves between two settings, on the same
questions (docs/plan.md, N3: one corpus against a question's own pool).

    IT=hybrid_ircot_guard_titles_unsup; KT=orchestrator_guard_wide_unsup_keepans_thin
    python -m src.eval.margin_shift --out margin_shift_corpus_hotpot_explore \
        --pool ${IT}_hotpot_explore=${KT}_hotpot_explore \
        --corpus ${IT}_corpus_hotpot_explore=${KT}_corpus_hotpot_explore

Each side is base=arm, two runs as agent_losses names them. A question's
margin is the arm's score minus the base's, and the shift is the mean over
questions of its margin in the corpus minus its margin in the pool. The four
scores of a question stay together when the questions are resampled (95%
bootstrap interval, 10,000 resamples, seed 13). Whether the arm leads within
either setting is agent_losses's test, not this one.

results/<out>.csv has one row per column of the runs' qa.csv (--fields): the
four means, the two margins, the shift and its interval.
"""
import argparse
from pathlib import Path

from src.eval.agent_losses import load_run, mean, write
from src.eval.stats import paired_bootstrap

# hops is the number of searches, n_context the distinct sentences they brought back
FIELDS = ("em", "f1", "retrieval_correct", "gold_recall", "para_recall", "hops", "n_context",
          "gen_calls", "latency_s")


def margin_shift(pool, corpus, field="em"):
    """pool and corpus are each (base rows, arm rows), {id: qa row}, all four
    on the same questions."""
    ids = list(pool[0])
    for rows in (pool[1], *corpus):
        assert set(rows) == set(ids), "the four runs are not on the same questions"
    out, margins = {"field": field, "n": len(ids)}, []
    for name, pair in (("pool", pool), ("corpus", corpus)):
        base, arm = ([float(rows[i][field]) for i in ids] for rows in pair)
        margins.append([b - a for a, b in zip(base, arm)])
        out.update({f"{name}_base": mean(base), f"{name}_arm": mean(arm),
                    f"{name}_margin": mean(margins[-1])})
    out["shift"], out["shift_lo"], out["shift_hi"] = paired_bootstrap(*margins)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="base=arm, the runs on the questions' own pools")
    ap.add_argument("--corpus", required=True, help="base=arm, the same two on the corpus")
    ap.add_argument("--fields", nargs="+", default=list(FIELDS))
    ap.add_argument("--out", required=True, help="results/<out>.csv")
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)

    pool, corpus = ([load_run(args.results, r)[0] for r in side.split("=")]
                    for side in (args.pool, args.corpus))
    table = [margin_shift(pool, corpus, f) for f in args.fields]
    write(Path(args.results) / f"{args.out}.csv", table)
    for t in table:
        print(f"{t['field']}: pool {t['pool_arm']:.3f} vs {t['pool_base']:.3f} ({t['pool_margin']:+.3f}), "
              f"corpus {t['corpus_arm']:.3f} vs {t['corpus_base']:.3f} ({t['corpus_margin']:+.3f}), "
              f"shift {t['shift']:+.3f} [{t['shift_lo']:+.3f}, {t['shift_hi']:+.3f}]")


if __name__ == "__main__":
    main()
