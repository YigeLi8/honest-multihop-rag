"""Fixed question folds, written once and committed.

The first 500 questions of each dev file are what I looked at while building
the harness and choosing knobs (exploration). Anything I want to claim is
tested once on a disjoint confirmation fold with criteria written down
before the run. Ids are listed in evaluation order.

    python -m data.folds

    hotpot_explore   hotpotqa dev positions 0-499
    hotpot_confirm   positions 500-1499
    2wiki_explore    2wiki dev positions 0-499
    2wiki_confirm    positions 500-1499
    musique_explore  musique dev (shuffled at prep) positions 0-499
    musique_confirm  1000 ids stratified by composition shape, seed 13,
                     drawn from positions 500 onward

    python -m data.folds --train-mem

    hotpot_train_mem   1000 hotpotqa train questions, seed 13, sampled from
                     every record of the processed train file in its order
                     (itself shuffled with seed 13 at prep). The experience
                     memory of Stage 6 (A5, A7) was built on it; drawn on 9
                     Nov without a script, this is the draw that reproduces
                     it id for id. Run before --train-hard, which leaves it out

    python -m data.folds --train-hard

    hotpot_train_hard  500 hotpotqa train questions of level hard (the dev
                     set is all hard), seed 17, none from the first 20,000
                     train records (the answer guard's wording rule was
                     written on those) or from hotpot_train_mem (the
                     experience memory was built on it). Fresh questions
                     for choosing agent changes once the exploration fold
                     has been read for one (docs/plan.md, Stage 6b)

    python -m data.folds --confirm2

    hotpot_confirm2  hotpotqa dev positions 1500-2499, the next thousand
                     after hotpot_confirm by the same rule. Drawn 30 Nov for
                     the agent's confirmation (docs/preregistration_3.md),
                     which reads it pooled with hotpot_confirm; no QA run had
                     used these ids

    python -m data.folds --confirm3

    2wiki_confirm2   2wiki dev positions 1500-2499
    hotpot_confirm3  hotpotqa dev positions 2500-4499
                     Drawn 12 Dec for docs/preregistration_5.md, the next ids
                     after the folds above by the same rule. No QA run had
                     used any of them (the bm25 retrieval tables over the
                     whole dev files hold every id)

    python -m data.folds --musique-confirm2

    musique_confirm2 the 917 musique dev questions in neither musique fold,
                     in file order. Drawn 13 Dec for docs/preregistration_5.md;
                     no model had answered any of them (the bm25 tables and
                     logs over the whole dev file hold every id)
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

PROCESSED = Path(__file__).resolve().parent / "processed"
OUT = Path(__file__).resolve().parent.parent / "results" / "folds"


def ids_and_types(name):
    ids, types = [], []
    with open(PROCESSED / f"{name}_dev.jsonl") as f:
        for line in f:
            d = json.loads(line)
            ids.append(d["id"])
            types.append(d.get("qtype") or "")
    return ids, types


def stratified(ids, types, n, seed):
    by_type = defaultdict(list)
    for i, t in zip(ids, types):
        by_type[t].append(i)
    rng = random.Random(seed)
    total = len(ids)
    picked = []
    for t in sorted(by_type):
        pool = by_type[t]
        k = round(n * len(pool) / total)
        picked += rng.sample(pool, min(k, len(pool)))
    rng.shuffle(picked)
    return picked[:n]


def write(name, ids):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.txt", "w") as f:
        f.write("\n".join(ids) + "\n")
    print(f"{name}: {len(ids)} ids")


def main(seed=13):
    for ds, label in (("hotpotqa", "hotpot"), ("2wiki", "2wiki"), ("musique", "musique")):
        if not (PROCESSED / f"{ds}_dev.jsonl").exists():
            print(f"{label}: no {ds}_dev.jsonl in data/processed, its folds left as committed")
            continue
        ids, types = ids_and_types(ds)
        write(f"{label}_explore", ids[:500])
        if label == "musique":
            write("musique_confirm", stratified(ids[500:], types[500:], 1000, seed))
        else:
            write(f"{label}_confirm", ids[500:1500])


def confirm2(ids=None):
    """The agent's second confirmation fold: hotpot dev positions 1500-2499."""
    ids = ids if ids is not None else ids_and_types("hotpotqa")[0]
    assert len(ids) >= 2500
    return ids[1500:2500]


def confirm3(wiki=None, hotpot=None):
    """Preregistration 5's folds: 2wiki dev positions 1500-2499 and hotpot dev
    positions 2500-4499."""
    wiki = wiki if wiki is not None else ids_and_types("2wiki")[0]
    hotpot = hotpot if hotpot is not None else ids_and_types("hotpotqa")[0]
    assert len(wiki) >= 2500 and len(hotpot) >= 4500
    return wiki[1500:2500], hotpot[2500:4500]


def musique_confirm2(ids=None, used=None):
    """Preregistration 5's musique fold: what explore and confirm leave."""
    ids = ids if ids is not None else ids_and_types("musique")[0]
    if used is None:
        used = [i for f in ("musique_explore", "musique_confirm")
                for i in (OUT / f"{f}.txt").read_text().split()]
    left = [i for i in ids if i not in set(used)]
    assert len(left) == len(ids) - len(set(used)), "a fold holds an id the file does not"
    return left


def train_ids():
    """Every id of the processed train file, in file order, read from the head
    of each record (the train file is 0.9 GB)."""
    ids = []
    with open(PROCESSED / "hotpotqa_train.jsonl") as f:
        for line in f:
            ids.append(re.search(r'"id": "([^"]+)"', line[:4000]).group(1))
    return ids


def train_mem(n=1000, seed=13, ids=None):
    """The memory's train fold: a seeded sample of all train ids."""
    return random.Random(seed).sample(ids if ids is not None else train_ids(), n)


def train_hard(n=500, seed=17, skip=20000):
    """Ids of hard train questions outside the first `skip` records and the
    memory's train fold, in a seeded order. Reads only the head of each
    record (the train file is 0.9 GB)."""
    mem = set((OUT / "hotpot_train_mem.txt").read_text().split())
    pool = []
    with open(PROCESSED / "hotpotqa_train.jsonl") as f:
        for k, line in enumerate(f):
            if k < skip:
                continue
            head = line[:4000]
            qid = re.search(r'"id": "([^"]+)"', head).group(1)
            if re.search(r'"level": "hard"', head) and qid not in mem:
                pool.append(qid)
    return random.Random(seed).sample(pool, n)


if __name__ == "__main__":
    if "--train-mem" in sys.argv:
        write("hotpot_train_mem", train_mem())
    elif "--train-hard" in sys.argv:
        write("hotpot_train_hard", train_hard())
    elif "--confirm2" in sys.argv:
        write("hotpot_confirm2", confirm2())
    elif "--musique-confirm2" in sys.argv:
        write("musique_confirm2", musique_confirm2())
    elif "--confirm3" in sys.argv:
        if (PROCESSED / "2wiki_dev.jsonl").exists():
            for name, ids in zip(("2wiki_confirm2", "hotpot_confirm3"), confirm3()):
                write(name, ids)
        else:
            # no 2wiki file here: hotpot's fold only, 2wiki's left as committed
            hotpot = ids_and_types("hotpotqa")[0]
            write("hotpot_confirm3", confirm3(wiki=[None] * 2500, hotpot=hotpot)[1])
            print("2wiki: no 2wiki_dev.jsonl in data/processed, 2wiki_confirm2 left as committed")
    else:
        main()
