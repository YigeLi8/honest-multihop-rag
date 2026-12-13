# Preregistration 4: the agent against ircot at the same number of calls

Fourth set, after `docs/preregistration_3.md`. There the frozen agent
answered more held-out hotpot questions exactly right than the ircot chosen
for it (+0.022 [+0.003, +0.041], p 0.028), at 2.7 times the model calls, and
the file says that this is not a result at equal compute. This one asks the
question it left open: does the lead hold when ircot spends as many calls?

Status: written 12 Dec 2026, before any sampled run of any config on any
fold; every run in this repository so far decodes greedily. What I had seen
when writing it: everything in preregistration 3 on both folds. The agent has
not changed since, and the new baseline has no setting that was tried on
these folds or on any other.

## Scope

- Reader, prompts, device, retrieval, tests and definitions as in
  preregistration 3: Qwen2.5-7B-Instruct at 4 bits through MLX, hybrid
  retrieval at k=10 over each question's own pool, one Apple M5 Pro.
- Analysis set: hotpot_confirm and hotpot_confirm2 pooled, 2000 questions,
  paired on the same ids. Each fold is also reported; that decides nothing.
- A4 is the frozen agent, its committed runs. IT is the ircot chosen on 17
  Nov (guard, titles, B6), its committed runs.
- V3, the new baseline: three chains of IT per question and a vote. The first
  chain is IT's committed greedy run; two more are sampled at temperature 0.7
  with seeds 1 and 2, every completion of a chain, the queries of the loop
  and the answer read (`configs/hybrid_guard_titles_unsup_t07.yaml`, runs
  `hybrid_ircot_guard_titles_unsup_t07s{1,2}_hotpot_confirm{,2}`). The answer
  is the majority over normalized answers; when all three differ the greedy
  chain's stands (`python -m src.eval.vote`). A sampled completion depends
  only on the seed and the prompt, so a run repeats.
- Budget: three chains are about 8.7 calls a question against the agent's
  7.8, about 5000 prompt tokens against 3200, and 5.5 s against 4.4. On all
  three the larger share is ircot's.
- Temperature 0.7, three chains and the vote are the usual form of
  self-consistency. Three is the smallest number with a majority and the one
  that matches the agent's calls. No other temperature, number or rule has
  been run.

## Hypotheses

- M1 (primary, one test at 0.05): A4 vs V3, EM, n=2000. Holds: A4 higher,
  exact McNemar p < 0.05 and the 95% interval excludes 0. Behind: V3 higher
  with p < 0.05. Anything else: the lead is not shown at matched calls.
- Descriptive, no pass or fail: V3 vs IT, what the vote buys; each sampled
  chain alone against IT; F1, F1 at 0.5 and containment; each fold; bridge
  and comparison questions; how often the three chains agree, and EM by
  agreement; calls, prompt tokens and seconds.

Power, for planning: P1 had 384 of 2000 questions discordant. At that rate a
true margin of +0.028 is found about 8 times in 10, +0.02 about half the
time, +0.01 about 1 in 6. If the vote gives ircot even a point, M1 will
probably not pass. A miss then says that the lead is not shown at matched
calls, not that there is none; the interval is what to read.

## If it fails

It is reported where a pass would be, and from then on preregistration 3's
P1 is quoted with it: more right answers at 2.7 times the calls, not shown at
matched calls. Nothing is run again with another temperature, seed, number of
chains, vote rule or fold. A crashed run is run again from scratch with the
same settings and listed under Deviations.

## Not claimed

- Everything in preregistration 3's list.
- Calls are matched, not tokens or seconds, and sampling with a vote is one
  way of spending them. A larger k is another (k=20 gave ircot +0.010
  [-0.009, +0.029] on hotpot_confirm in preregistration 2).
- The two folds were read once before, for preregistration 3. Nothing in A4,
  IT or V3 was chosen from that reading, but they are not unseen questions.

## Outcomes

To be filled in after the runs.

## Deviations

Anything that departs from the above, with date and reason.

- 12 Dec, before any vote was counted: the prompt tokens of three chains
  were written as about 5100; three times ircot's committed mean is 5042.
