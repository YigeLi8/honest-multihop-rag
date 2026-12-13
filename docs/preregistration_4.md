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

## Outcomes (13 Dec 2026)

The four sampled runs, 12 and 13 Dec, 1000 ids each, all at this file's own
commit (4082e96), none crashed. Paired differences with 95% paired-bootstrap
CIs; exact two-sided McNemar. Lost / won: the questions the agent gets wrong
where V3 is right, and the reverse. Files: `results/agent_calls_hotpot_
{confirm,confirm2,pooled}_*`, the vote in `results/hybrid_ircot_guard_titles_
unsup_vote3_hotpot_confirm{,2}_*`.

| Test | Pooled, n=2000 | Rule | Outcome |
|---|---|---|---|
| M1 A4 vs V3, EM | 0.553 vs 0.5315, +0.0215 [+0.0025, +0.040], 167 lost / 210 won, p 0.030 | A4 higher, p < 0.05, CI excludes 0 | holds |

Against three voted chains of ircot the agent answers more questions exactly
right, with 7.8 calls against 8.6, 3200 prompt tokens against 5000 and 4.4 s
against 5.4. It holds as narrowly as P1 of preregistration 3 (two questions
the other way and p is 0.0502), and it is not a second confirmation of it:
the agent and the questions are the same, and V3 gives IT's answer on all but
56 of them.

Descriptive:

- The vote buys ircot nothing: 0.5315 against IT's 0.531, +0.0005 [-0.005,
  +0.006], 15 lost and 16 won. The three chains give one answer on 1646 of
  the 2000. The sampled chains ask other follow-ups but bring back nearly the
  same sentences: 14.4 different ones over the three against 13.1 in one, all
  the gold on 0.802 against 0.761 (the agent 0.844), and no read sees them
  together. One of the three chains is right on 0.576, above the agent's
  0.553: the right answer is sometimes there and the vote does not pick it.
- The sampled chains alone are 0.521 (seed 1, -0.010 [-0.020, +0.000]) and
  0.5375 (seed 2, +0.0065 [-0.004, +0.017]), so ircot moves by 0.0165 on the
  seed alone. Against seed 2 alone the agent is +0.0155 [-0.0035, +0.0345],
  p 0.12.
- EM by agreement: where the three agree, V3 0.587 and the agent 0.580 (134
  lost, 122 won); where they do not (354 questions), 0.271 and 0.427 (33 and
  88). That does not say why the agent leads: the 4 Nov agent, behind V3
  overall, has the same split.
- Each fold: hotpot_confirm +0.032 [+0.007, +0.059], 71 / 103, p 0.019;
  hotpot_confirm2 +0.011 [-0.017, +0.039], 96 / 107, p 0.48. The second
  thousand alone does not show it, as in preregistration 3.
- Containment +0.0195 [+0.0005, +0.0375] just excludes 0; F1 +0.011 [-0.006,
  +0.028] and F1 at 0.5 +0.0125 [-0.0065, +0.031] do not.
- Bridge questions (n=1588) +0.030 [+0.008, +0.052], 128 / 175, p 0.008;
  comparison (n=412) -0.010 [-0.051, +0.032], 39 / 35, p 0.73.

Preregistration 3's P1 keeps its cost beside it, 2.7 times ircot's calls.
What this adds is that ircot does not catch up by spending those calls on two
more sampled chains and a vote. Other ways of spending them are not tested
here.

## Deviations

Anything that departs from the above, with date and reason.

- 12 Dec, before any vote was counted: the prompt tokens of three chains
  were written as about 5100; three times ircot's committed mean is 5042.
- 12 Dec, after the first sampled run and before any vote: `src/eval/vote.py`
  stops when two of its runs are the same run. The rule did not change.
- Temperature and seed are not in a run's files, only in its command
  (`configs/hybrid_guard_titles_unsup_t07.yaml`, `--seed 1` and `--seed 2`)
  and its name.
