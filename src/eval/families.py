"""Preregistered paired tests, with Holm inside families that may span
datasets.

    python -m src.eval.families --out NAME --data FILE [FILE ...] \
        --test P1 BASE=ARM --test P1 BASE2=ARM2 --test P2 BASE3=ARM3

agent_losses adjusts within one base on one set of questions, so for
preregistration 3 the family of P2 and P3, two bases, had to be adjusted by
hand. Here every --test names its family, and the tests of a family may have
other bases, other questions and other datasets; --data takes every file the
gold is in. A run may be a+b, two folds read as one, as in agent_losses.

Writes results/NAME_tests.csv, one row per test in the order given: the
family, the columns of agent_losses.paired (its bootstrap, exact McNemar, F1,
containment, question types, calls and seconds), then p_holm, Holm over the
raw p of every test in the family, and the verdict:

    holds       EM is up, p_holm < 0.05 and the 95% interval is above 0
    behind      EM is down, p_holm < 0.05 and the interval is below 0
    not shown   anything else

The verdict is taken on the unrounded numbers. Every p is written with three
significant digits, so a small one does not become 0.0, and the other numbers
with four decimals.
"""
import argparse
from pathlib import Path

from src.eval.agent_losses import load_gold, load_run, paired, write
from src.eval.stats import holm

LAST = ("p_holm", "verdict")


def verdict(t):
    if t["p_holm"] < 0.05 and t["d_em"] > 0 and t["d_em_lo"] > 0:
        return "holds"
    if t["p_holm"] < 0.05 and t["d_em"] < 0 and t["d_em_hi"] < 0:
        return "behind"
    return "not shown"


def score(tests, runs, gold):
    """tests: (family, base, arm); runs: {name: (rows, traces)}. One unrounded
    row per test, in order."""
    out = [{"family": family, **paired(base, arm, runs[base][0], runs[arm][0], gold, runs[arm][1])}
           for family, base, arm in tests]
    for family in {t["family"] for t in out}:
        own = [t for t in out if t["family"] == family]
        for t, p in zip(own, holm([t["p"] for t in own])):
            t["p_holm"] = p
            t["verdict"] = verdict(t)
    return out


def digits(column, value):
    """p values as text with three significant digits; write rounds what is
    still a number to four decimals."""
    is_p = column == "p" or column.startswith("p_")
    return f"{value:.3g}" if is_p and isinstance(value, float) else value


def written(table):
    """The rows as the file has them: every column in every row, since two
    datasets have other question types, p_holm and the verdict last."""
    columns = [c for c in dict.fromkeys(c for t in table for c in t) if c not in LAST] + list(LAST)
    return [{c: digits(c, t.get(c, "")) for c in columns} for t in table]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs=2, action="append", required=True, metavar=("FAMILY", "BASE=ARM"),
                    help="one test; Holm over all the tests of FAMILY")
    ap.add_argument("--data", nargs="+", required=True, help="the data files the gold is in")
    ap.add_argument("--out", required=True, help="results/<out>_tests.csv")
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    for family, pair in args.test:
        if pair.count("=") != 1:
            ap.error(f"--test {family} {pair}: not a base=arm")
    tests = [(family, *pair.split("=")) for family, pair in args.test]
    if len(set(tests)) < len(tests):
        ap.error("a test is given twice, and would count twice in its family")

    runs = {r: load_run(args.results, r) for r in dict.fromkeys(r for t in tests for r in t[1:])}
    gold = load_gold(args.data, {i for rows, _ in runs.values() for i in rows})
    for r, (rows, _) in runs.items():
        missing = [i for i in rows if i not in gold]
        if missing:
            raise SystemExit(f"{r}: {len(missing)} questions are in none of the --data files, "
                             f"e.g. {missing[0]}")
    table = score(tests, runs, gold)
    write(Path(args.results) / f"{args.out}_tests.csv", written(table))
    for t in table:
        print(f"{t['family']} {t['verdict']}: n {t['n']} em {t['em_arm']:.3f} vs {t['em_base']:.3f} "
              f"d {t['d_em']:+.3f} [{t['d_em_lo']:+.3f}, {t['d_em_hi']:+.3f}] {t['lost']}/{t['won']} "
              f"p {t['p']:.3g} holm {t['p_holm']:.3g} | f1 {t['d_f1']:+.3f} contain {t['d_contain']:+.3f} | "
              f"calls {t['gen_calls_arm']:.1f} vs {t['gen_calls_base']:.1f} | {t['arm']} - {t['base']}")


if __name__ == "__main__":
    main()
