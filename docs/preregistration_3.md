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

## Outcomes

To be filled in after the runs.

## Deviations

Anything that departs from the above, with date and reason.
