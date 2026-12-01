# Preregistration 3: the agent on held-out questions

Third set of confirmation tests, after `docs/preregistration.md` and
`docs/preregistration_2.md`. It covers the agent of docs/plan.md Stage 6b
(`experience-memory`): a main agent that plans lookups and hands each to a
subagent that searches, keeps sentences and answers, with a final read over
the kept sentences. It was changed one step at a time between 15 and 20 Nov
on hotpot explore (dev positions 0-499) and hotpot_train_hard (500 hard train
questions), each change kept or dropped by a rule written before its run.

Status: written 30 Nov 2026, before any of the runs below. The kept changes
were frozen on 23 Nov; nothing changed after round 4 (20 Nov). What I had
seen of the folds read here when writing it:

- hotpot_confirm (dev positions 500-1499): the runs of the first two
  preregistrations and their analyses (bm25 at k=10 and 13, closed-book,
  hybrid ircot at k=10 and 20, rerank, the interventions, the reader cuts).
  No agent, no guarded ircot and no titles run on it.
- hotpot_confirm2 (dev positions 1500-2499, the next thousand by the same
  rule, written by `python -m data.folds --confirm2` for this): in no QA run.
  Its ids are in the full-dev first-stage bm25 table
  (`results/bm25_hotpot_dev_retrieval.csv`, August, retrieval only), seen
  only as part of its full-dev averages.

## Scope

- Reader, prompt, device, tests and definitions as in the first
  preregistration: Qwen2.5-7B-Instruct at 4 bits through MLX, greedy decoding
  (identical prompts give identical completions), one Apple M5 Pro; hybrid
  retrieval, k=10, over each question's distractor pool.
- Analysis set: hotpot_confirm and hotpot_confirm2 pooled, 2000 questions,
  every contrast paired on the same ids. Each fold is also reported on its
  own; that decides nothing.
- Runs (`.local_notes/queue22.sh`, in this order, the primary pair first),
  each on both folds as `<run>_hotpot_confirm` and `<run>_hotpot_confirm2`:

| label | what | config | run |
|---|---|---|---|
| A4 | the frozen agent (round 4) | `configs/orchestrator_guard_wide_unsup_keepans_thin.yaml` | `orchestrator_guard_wide_unsup_keepans_thin` |
| IT | the ircot chosen for this on 17 Nov (guard, titles, B6) | `configs/hybrid_guard_titles_unsup.yaml` | `hybrid_ircot_guard_titles_unsup` |
| IB6 | ircot with the agent's own answer step (guard, B6) | `configs/hybrid_guard_unsup.yaml` | `hybrid_ircot_guard_unsup` |
| A0 | the 4 Nov main agent, before Stage 6b | `configs/orchestrator.yaml` | `orchestrator` |
| IG | ircot with the guard | `configs/hybrid_guard.yaml` | `hybrid_ircot_guard` |
| I | ircot as in the first preregistration | `configs/hybrid.yaml` | `hybrid_ircot` |

  `hybrid_ircot_hotpot_confirm` is the first preregistration's run and is not
  re-run; I runs on hotpot_confirm2 only. Before writing this down, all six
  configs were run at this commit on 12 explore questions (seed 30) and gave
  their committed explore runs' answers, calls, stop reasons and notebooks
  on all 12; nothing on either confirmation fold was run for that.
- Scoring: `python -m src.eval.agent_losses` (paired bootstrap, 10,000
  resamples, seed 13, 95%; exact two-sided McNemar on the discordant
  questions), folds pooled by joining run names with `+`, into
  `results/agent_confirm_hotpot_{confirm,confirm2}_{losses,paired}.csv` and
  `results/agent_confirm_hotpot_pooled_paired.csv`.

## Hypotheses

Development numbers motivate; they are not thresholds. Both sides of every
agent-against-ircot contrast were chosen on the development folds, so I
expect the confirmation estimates to be smaller.

- P1 (primary), the agent answers more questions right than the ircot chosen
  for the confirmation. A4 vs IT, EM, n=2000. Development (explore and
  train_hard, n=1000): 0.556 vs 0.527, +0.029 [+0.001, +0.056], 83 lost and
  112 won. Pass: A4 higher, exact McNemar p < 0.05, and the 95% CI excludes
  0. One test at 0.05, in no family.
- P2 (secondary), the same against ircot with the agent's own answer step.
  A4 vs IB6. Development +0.058 [+0.033, +0.083], 51 lost and 109 won. Pass:
  A4 higher, Holm p < 0.05 over P2 and P3, and the CI excludes 0.
- P3 (secondary), the four rounds of Stage 6b hold on fresh questions. A4 vs
  A0. Development (explore only, the fold every round was chosen on): 0.576
  vs 0.540, +0.036, 4 lost and 22 won. Pass: as P2.
- Descriptive, no pass or fail: F1, F1 at 0.5 and containment beside EM for
  every contrast; each fold on its own; bridge and comparison questions;
  model calls and seconds per question; A0 vs I (+0.054 on explore); IT and
  IB6 against IG (titles and B6 on fresh questions); where A4's and A0's
  wrong answers are, by where the gold string was.

Power, for planning and not a rule: with the development discordance (195
of 1000) and a simulated exact McNemar at 0.05, 2000 questions find A4 ahead
of IT about 8 times in 10 if the true margin is +0.029 and about 5 in 10 at
+0.02; 1000 questions, about 5 and 3 in 10. That is why the second thousand
was added.

## Failed replication

As in the first two: a failed rule is reported where a pass would be,
development numbers are never substituted, and nothing is re-run with
another seed, prompt, k, config, fold or id list. If P1 fails, the agent's
margin over ircot is reported as not confirmed and the development +0.029 is
not claimed. A crashed run is re-run from scratch with the same config and
listed under Deviations.

## Not claimed

- Everything in the first two preregistrations' lists.
- One dataset (hotpot), one reader, distractor pools. The agent was not run
  on 2wiki or musique.
- The agent makes about 2.7 times ircot's model calls (7.8 against 2.9 on
  development). A pass says it gets more questions right at that cost, not
  that it is better at equal compute.
- The agent's changes were chosen on explore and train_hard. A pass confirms
  the frozen agent as a whole, not each change; P3 is the four rounds
  together.
- The experience memory is not part of A4; its gates stay as reported in
  docs/plan.md.

## Outcomes (1 Dec 2026)

Runs from queue22, 30 Nov 20:27 to 1 Dec 04:42 at 371a99a: the eleven runs
above, 1000 ids each in fold order, none crashed; I on hotpot_confirm is the
first preregistration's committed run. Paired differences with 95%
paired-bootstrap CIs; exact two-sided McNemar. Lost / won: the questions the
agent gets wrong where the other run is right, and the reverse. Files:
`results/agent_confirm_hotpot_*`, and each run's `_qa.csv` and
`_trace.jsonl`.

| Test | Pooled, n=2000 | Rule | Outcome |
|---|---|---|---|
| P1 A4 vs IT, EM | 0.553 vs 0.531, +0.022 [+0.003, +0.041], 170 lost / 214 won, p 0.028 | A4 higher, p < 0.05, CI excludes 0 | pass |
| P2 A4 vs IB6, EM | 0.553 vs 0.4915, +0.0615 [+0.043, +0.080], 119 / 242, Holm p 9e-11 | A4 higher, Holm p < 0.05, CI excludes 0 | pass |
| P3 A4 vs A0, EM | 0.553 vs 0.514, +0.039 [+0.028, +0.0505], 28 / 106, Holm p 1e-11 | as P2 | pass |

Holm over P2 and P3, by hand (Deviations): raw p 9.0e-11 and 7.1e-12,
adjusted 9.0e-11 and 1.4e-11.

P1 passes, narrowly: the CI's lower end is +0.003. The estimate is below
development's +0.029, as expected with both sides chosen there; the +0.029
is not claimed, +0.022 is the estimate. Beside it, not tested:

- Each fold: hotpot_confirm 0.544 vs 0.509, +0.035 [+0.010, +0.062], 70 /
  105, p 0.010; hotpot_confirm2 0.562 vs 0.553, +0.009 [-0.020, +0.038],
  100 / 109, p 0.58. The margin is mostly the first thousand; on the second
  the two are level. The two estimates are 1.3 standard errors apart, within
  what two folds of 1000 give by chance, but the first thousand alone would
  have passed and the second alone would not.
- F1 +0.013 [-0.005, +0.030] and F1 at 0.5 +0.015 [-0.004, +0.0335] do not
  exclude 0; containment +0.022 [+0.003, +0.0405] does. What is confirmed is
  exact match.
- Bridge questions (n=1588) +0.031 [+0.010, +0.054], p 0.006; comparison
  (n=412) -0.015 [-0.053, +0.027], p 0.55 (development +0.034 and +0.010).
- Cost: 7.8 model calls and 4.4 s per question against 2.9 and 1.8, 2.7 and
  2.4 times. As listed under Not claimed, this is more right answers at that
  cost, not at equal compute.

P2 and P3 are close to their development sizes (+0.058 and +0.036) and alike
on both folds (P2 +0.063 / +0.060, P3 +0.042 / +0.036), with F1 moving with
EM (P2 +0.058 [+0.041, +0.075], P3 +0.046 [+0.035, +0.057]). Bridge and
comparison: P2 +0.075 / +0.010, P3 +0.044 / +0.019.

Descriptive:

- A0 vs I, the 4 Nov agent against ircot as in the first preregistration:
  0.514 vs 0.478, +0.036 [+0.0165, +0.0555], 162 / 234, p 0.0003; +0.036 on
  each fold, against +0.054 [+0.018, +0.090] on explore. Not one of the
  tests.
- IT vs IG, titles and B6 on fresh questions: +0.041 [+0.0255, +0.0565], 86
  / 168, p 3e-7, the same as on development (+0.041 [+0.021, +0.061]); it was
  expected to be smaller (docs/plan.md, 17 Nov) and is not. IB6 vs IG, B6
  alone: +0.0015 [-0.001, +0.004], 2 / 5, p 0.45, against +0.012 [+0.006,
  +0.019], 0 / 12 on development. Of the agent's lead over ircot with its
  answer step (P2), about two thirds is what titles in ircot's read close
  (P1).
- Where the wrong answers are, both folds, by where the gold string was: A4
  894 wrong, read 622, dropped 150, never retrieved 102, yes/no gold 20; A0
  972 wrong, 613, 238, 102, 19. A4's 78 more right answers are, net, in
  dropped (-88), which rounds 2 and 4 worked on. Yes or no replies to span
  questions fall from 157 to 7 (the guard).

So, on 2000 held-out hotpot questions, the frozen agent answers more
questions exactly right than the ircot chosen for it, +0.022 [+0.003,
+0.041], at 2.7 times the model calls, and the four rounds of Stage 6b hold
together (+0.039 over the 4 Nov agent). Not shown: an F1 gain over IT, a
gain on comparison questions, a gain on each thousand, anything at equal
compute, anything beyond hotpot, distractor pools and this reader.

## Deviations

Anything that departs from the above, with date and reason.

- 2026-12-01, analysis. The queue passed P2 and P3 as separate --compare
  groups, so the scoring files' p_holm column is each one's raw p (printed
  as 0.0). The Holm adjustment over the two was done by hand from the raw
  exact p values, as in preregistration 2. No run crashed or was re-run.
