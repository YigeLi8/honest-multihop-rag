# honest-multihop-rag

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

hotpot, confirmation fold (`results/hotpot_confirm_decomposition.csv`):

| config | n | EM | F1 | retrieval correct | cell [95% Wilson] | cell / right answers | closed book EM |
|---|---|---|---|---|---|---|---|
| bm25, single hop, k=10 | 1000 | 0.415 | 0.540 | 0.502 | 0.131 [0.112, 0.153] | 0.316 | 0.173 |
| bm25, single hop, k=13 | 1000 | 0.441 | 0.571 | 0.610 | 0.106 [0.088, 0.127] | 0.240 | 0.173 |
| hybrid ircot, k=10 | 1000 | 0.466 | 0.606 | 0.774 | 0.060 [0.047, 0.076] | 0.129 | 0.173 |
| hybrid ircot, rerank 20->5 | 1000 | 0.484 | 0.620 | 0.657 | 0.106 [0.088, 0.127] | 0.219 | 0.173 |

musique, confirmation fold (`results/musique_confirm_decomposition.csv`):

| config | n | EM | F1 | retrieval correct | cell [95% Wilson] | cell / right answers | closed book EM |
|---|---|---|---|---|---|---|---|
| bm25, single hop, k=10 | 1000 | 0.138 | 0.224 | 0.169 | 0.078 [0.063, 0.096] | 0.565 | 0.032 |
| bm25, single hop, k=7 | 1000 | 0.152 | 0.250 | 0.243 | 0.073 [0.059, 0.091] | 0.480 | 0.032 |
| hybrid, single hop | 1000 | 0.173 | 0.273 | 0.278 | 0.074 [0.059, 0.092] | 0.428 | 0.032 |
| hybrid ircot, k=10 | 1000 | 0.223 | 0.337 | 0.553 | 0.051 [0.039, 0.066] | 0.229 | 0.032 |

2wiki, confirmation fold (`results/2wiki_confirm_decomposition.csv`):

| config | n | EM | F1 | retrieval correct | cell [95% Wilson] | cell / right answers | closed book EM |
|---|---|---|---|---|---|---|---|
| bm25, single hop, k=10 | 1000 | 0.320 | 0.368 | 0.365 | 0.133 [0.113, 0.155] | 0.416 | 0.214 |
| bm25, single hop, k=13 | 1000 | 0.349 | 0.400 | 0.491 | 0.102 [0.085, 0.122] | 0.292 | 0.214 |

The preregistered tests on hotpot:

| test | metric | a -> b | value | diff [95% CI] | only a / only b | Holm p | verdict |
|---|---|---|---|---|---|---|---|
| H1 | illusion | bm25 -> hybrid_ircot | 0.131 -> 0.060 | -0.071 [-0.090, -0.052] | 88 / 17 | 2e-12 | pass |
| H4 | illusion | bm25_k13 -> hybrid_ircot | 0.106 -> 0.060 | -0.046 [-0.063, -0.029] | 63 / 17 | 2.3e-07 | pass |
| H2 | em | bm25_k13 -> hybrid_ircot | 0.441 -> 0.466 | +0.025 [+0.002, +0.048] | 57 / 82 | - | pass, small difference |
| H3a | retrieval_correct | hybrid_ircot -> hybrid_ircot_rerank | 0.774 -> 0.657 | -0.117 [-0.146, -0.088] | 178 / 61 | 5.5e-14 | pass |
| H3b | em | hybrid_ircot -> hybrid_ircot_rerank | 0.466 -> 0.484 | +0.018 [-0.005, +0.041] | 62 / 80 | - | pass |

(`results/confirm_prereg.csv`; the rules are in `docs/preregistration.md`.)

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

| dataset | n | cell | parametric | yesno | shortcut | paragraph | partial | none | unexplained | shortcut, evidence-first order | file |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hotpot | 1000 | 131 | 42 | 2 | 81 | 3 | 3 | 0 | 6 | 105 | `hotpot_confirm_decomposition.csv` |
| musique | 1000 | 78 | 9 | 0 | 67 | 0 | 2 | 0 | 2 | 71 | `musique_confirm_decomposition.csv` |
| 2wiki | 1000 | 133 | 56 | 0 | 57 | 8 | 9 | 3 | 20 | 94 | `2wiki_confirm_decomposition.csv` |

Most of the cell is an answer read off the one gold sentence that holds it,
with the hop that should lead there missing from the context; on 2wiki the
closed-book knowledge is about as large a part. The evidence-first order
(shortcut before parametric, `bucket_alt`) is in the same files and keeps
shortcut the largest cause on all three.

## The ablation: what the reader is handed

The same questions answered from controlled contexts: only the gold
sentences, only the gold sentence holding the answer, only the bridge
sentences (gold without the answer), and only distractors.

| dataset | context given | n | EM [95% Wilson] | closed book, same ids | sentences |
|---|---|---|---|---|---|
| hotpot | gold | 1000 | 0.630 [0.600, 0.659] | 0.173 | 2.430 |
| hotpot | answer_only | 825 | 0.550 [0.516, 0.584] | 0.126 | 1.050 |
| hotpot | bridge_only | 825 | 0.121 [0.101, 0.145] | 0.126 | 1.460 |
| hotpot | distractors | 996 | 0.139 [0.118, 0.161] | 0.171 | 9.990 |
| musique | gold | 1000 | 0.436 [0.406, 0.467] | 0.032 | 2.640 |
| musique | answer_only | 941 | 0.422 [0.391, 0.454] | 0.029 | 1.020 |
| musique | bridge_only | 941 | 0.027 [0.018, 0.039] | 0.029 | 1.630 |
| musique | distractors | 1000 | 0.015 [0.009, 0.025] | 0.032 | 5.000 |
| 2wiki | gold | 1000 | 0.550 [0.519, 0.581] | 0.214 | 2.420 |
| 2wiki | answer_only | 845 | 0.486 [0.453, 0.520] | 0.186 | 1.000 |
| 2wiki | bridge_only | 845 | 0.082 [0.065, 0.102] | 0.186 | 1.360 |
| 2wiki | distractors | 1000 | 0.144 [0.124, 0.167] | 0.214 | 9.720 |

(`results/interventions_{hotpot,musique,2wiki}_confirm_summary.csv`)

| dataset | a -> b | n | EM | diff [95% CI] | only a / only b | Holm p |
|---|---|---|---|---|---|---|
| hotpot | gold -> answer_only | 825 | 0.593 -> 0.550 | -0.042 [-0.068, -0.017] | 77 / 42 | 0.005 |
| hotpot | bridge_only -> answer_only | 825 | 0.121 -> 0.550 | +0.429 [+0.393, +0.466] | 16 / 370 | < 1e-4 |
| hotpot | closed_book -> bridge_only | 825 | 0.126 -> 0.121 | -0.005 [-0.029, +0.019] | 56 / 52 | 0.773 |
| musique | gold -> answer_only | 941 | 0.442 -> 0.422 | -0.020 [-0.049, +0.009] | 110 / 91 | 0.408 |
| musique | bridge_only -> answer_only | 941 | 0.027 -> 0.422 | +0.395 [+0.364, +0.427] | 4 / 376 | < 1e-4 |
| musique | closed_book -> bridge_only | 941 | 0.029 -> 0.027 | -0.002 [-0.015, +0.011] | 20 / 18 | 0.871 |
| 2wiki | gold -> answer_only | 845 | 0.542 -> 0.486 | -0.056 [-0.091, -0.020] | 144 / 97 | 0.003 |
| 2wiki | bridge_only -> answer_only | 845 | 0.082 -> 0.486 | +0.405 [+0.369, +0.439] | 12 / 354 | < 1e-4 |
| 2wiki | closed_book -> bridge_only | 845 | 0.186 -> 0.082 | -0.104 [-0.131, -0.077] | 117 / 29 | < 1e-4 |

(`results/interventions_{hotpot,musique,2wiki}_confirm_paired.csv`)

The answer-bearing sentence alone carries most of what the gold evidence is
worth; the bridge sentences alone are at closed-book level on hotpot and musique and
below it on 2wiki, where the closed-book run knows more of the answers. That is why
completing the evidence moves the cell far more than it moves EM.

## When ircot stops

The stop audit sorts the ircot runs by why the loop ended: the model said it
was done, it repeated a query, or it hit the cap. A stop is premature when
the model stopped itself (done or a repeated query) with the gold not
complete.

| run, confirm | stop | n | share | EM [95% Wilson] | retrieval correct | stopped with gold missing | gold never complete | hops |
|---|---|---|---|---|---|---|---|---|
| hybrid_ircot_hotpot | all | 1000 | 1.000 | 0.466 [0.435, 0.497] | 0.774 | 0.162 | 0.226 | 2.177 |
| hybrid_ircot_hotpot | repeated_query | 385 | 0.385 | 0.475 [0.426, 0.525] | 0.738 | 0.262 | 0.262 | 1.987 |
| hybrid_ircot_hotpot | max_hops | 378 | 0.378 | 0.442 [0.393, 0.492] | 0.831 | 0.000 | 0.169 | 3.000 |
| hybrid_ircot_hotpot | done | 237 | 0.237 | 0.489 [0.426, 0.553] | 0.743 | 0.257 | 0.257 | 1.173 |
| hybrid_ircot_musique | all | 1000 | 1.000 | 0.223 [0.198, 0.250] | 0.553 | 0.381 | 0.447 | 2.625 |
| hybrid_ircot_musique | repeated_query | 659 | 0.659 | 0.208 [0.179, 0.240] | 0.511 | 0.489 | 0.489 | 2.426 |
| hybrid_ircot_musique | done | 128 | 0.128 | 0.289 [0.218, 0.373] | 0.539 | 0.461 | 0.461 | 1.359 |
| hybrid_ircot_musique | max_hops | 213 | 0.213 | 0.230 [0.179, 0.291] | 0.690 | 0.000 | 0.310 | 4.000 |

(`results/hotpot_stop_audit_summary.csv`, `results/musique_stop_audit_summary.csv`)

On the confirmation folds a premature stop ends 0.162 of the hotpot
questions (EM 0.253 on them, against 0.524 where the gold was complete) and
0.381 of the musique questions (EM 0.113 on them, against 0.311 where the
gold was complete). The cap is not where the evidence is lost: a run that
hits it has the highest retrieval correct of the three on both datasets.

## Experience memory: five gates, all closed

The second half of the project asked whether a memory of past retrieval
outcomes can tell when a lesson applies. Each gate had a control fixed before
its run; none was passed, and the confirmation fold was spent only where the
plan said so (D1-D3, C0-C3).

| gate | what was tested | reference | difference [95% CI] | file |
|---|---|---|---|---|
| 1 routing, hotpot | which retriever per question, replayed arms | best single arm 0.634, oracle 0.735 | largest of 32 routed rows (pool): +0.004 [-0.006, +0.015] (paired bootstrap over questions) | `results/hotpot_arms_routed.csv` |
| 1 routing, musique | which retriever per question, replayed arms | best single arm 0.326, oracle 0.411 | largest of 14 routed rows (question_dense_knn5): +0.011 +- 0.004 sd over 10 half-splits, no test in this table | `results/musique_mac_arms_routed.csv` |
| 1 routing, 2wiki | which retriever per question, replayed arms | best single arm 0.573, oracle 0.626 | largest of 14 routed rows (size): +0.000 +- 0.000 sd over 10 half-splits, no test in this table | `results/2wiki_arms_routed.csv` |
| 1 routing, musique, fit on explore, scored on confirm | which retriever per question, replayed arms | best single arm 0.324, oracle 0.409 | largest of 14 routed rows (question_knn5_discordant): +0.009 (one split, no test in this table) | `results/arms_foldsplit/musique_mac_arms_routed.csv` |
| 2 deepening, hotpot | the answer side of deepening: ircot k=20 against k=10, confirm | all gold 0.774 -> 0.925, +0.151 [+0.128, +0.174] | EM 0.466 -> 0.476, +0.010 [-0.009, +0.029], 43 / 53, p 0.358 | `hybrid_ircot_k20_hotpot_confirm_qa.csv` against `hybrid_ircot_hotpot_confirm_qa.csv` (paired here) |
| 3 reader cut, hotpot | k=20 context cut to gold, confirm (n 1000) | full context EM 0.476 | +0.134 [+0.106, +0.161], Holm p < 1e-4 | `reader_ctx_hotpot_confirm_paired.csv` |
| 3 reader cut, hotpot | k=20 context cut to rerank3, confirm (n 1000) | full context EM 0.476 | -0.031 [-0.057, -0.005], Holm p 0.076 | `reader_ctx_hotpot_confirm_paired.csv` |
| 3 reader cut, hotpot | k=20 context cut to rerank5, confirm (n 1000) | full context EM 0.476 | -0.017 [-0.042, +0.008], Holm p 0.255 | `reader_ctx_hotpot_confirm_paired.csv` |
| 3 reader cut, hotpot | k=20 context cut to learned3, confirm (n 1000) | full context EM 0.476 | -0.022 [-0.050, +0.005], Holm p 0.255 | `reader_ctx_hotpot_confirm_paired.csv` |
| 4 agent memory v1 | region memory on the main agent, explore (n 500) | no memory EM 0.540 | -0.004 [-0.024, +0.014], 13 / 11, p 0.839 | `orchestrator_mem_hotpot_explore_paired.csv` |
| 4 agent memory v1 | global memory on the main agent, explore (n 500) | no memory EM 0.540 | -0.034 [-0.066, -0.002], 42 / 25, p 0.050 | `orchestrator_mem_hotpot_explore_paired.csv` |
| 4 agent memory v1 | shuffled memory on the main agent, explore (n 500) | no memory EM 0.540 | +0.006 [-0.014, +0.026], 11 / 14, p 0.690 | `orchestrator_mem_hotpot_explore_paired.csv` |
| 4 agent memory v1 | flat memory on the main agent, explore (n 500) | no memory EM 0.540 | -0.032 [-0.062, +0.000], 39 / 23, p 0.056 | `orchestrator_mem_hotpot_explore_paired.csv` |
| 5 agent memory v2 | region memory on the main agent, explore (n 500) | no memory EM 0.540 | +0.006 [-0.022, +0.034], 24 / 27, p 0.780 | `orchestrator_mem2_hotpot_explore_paired.csv` |
| 5 agent memory v2 | global memory on the main agent, explore (n 500) | no memory EM 0.540 | -0.012 [-0.042, +0.018], 32 / 26, p 0.512 | `orchestrator_mem2_hotpot_explore_paired.csv` |
| 5 agent memory v2 | shuffled memory on the main agent, explore (n 500) | no memory EM 0.540 | +0.004 [-0.020, +0.030], 20 / 22, p 0.878 | `orchestrator_mem2_hotpot_explore_paired.csv` |
| 5 agent memory v2 | flat memory on the main agent, explore (n 500) | no memory EM 0.540 | -0.024 [-0.052, +0.004], 33 / 21, p 0.134 | `orchestrator_mem2_hotpot_explore_paired.csv` |
| 5 agent memory v2 | region build, subagent steps shown a lesson vs held out | success 0.624 (n 1456) vs 0.624 (n 1537) | -0.000 [-0.035, +0.034] | `results/agent_memory/build_summary2.csv` |
| 5 agent memory v2 | region build, planner steps shown a lesson vs held out | success 0.949 (n 137) vs 0.972 (n 144) | -0.023 [-0.069, +0.022] | `results/agent_memory/build_summary2.csv` |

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

| test | comparison | n | EM | diff [95% CI] | lost / won | p | F1 diff [95% CI] | calls |
|---|---|---|---|---|---|---|---|---|
| P1 | round 4 agent vs ircot G+titles+B6 (IT) | 2000 | 0.531 -> 0.553 | +0.022 [+0.003, +0.041] | 170 / 214 | p 0.028 | +0.013 [-0.005, +0.030] | 2.9 -> 7.8 |
| P2 | round 4 agent vs ircot G+B6, its answer step (IB6) | 2000 | 0.491 -> 0.553 | +0.061 [+0.043, +0.080] | 119 / 242 | Holm p 9e-11 | +0.058 [+0.041, +0.075] | 2.9 -> 7.8 |
| P3 | round 4 agent vs the 4 Nov agent (A0) | 2000 | 0.514 -> 0.553 | +0.039 [+0.028, +0.051] | 28 / 106 | Holm p 1.4e-11 | +0.046 [+0.035, +0.057] | 7.3 -> 7.8 |

P1, apart:

| P1, part | n | EM | diff [95% CI] | lost / won | p | file |
|---|---|---|---|---|---|---|
| hotpot_confirm | 1000 | 0.509 -> 0.544 | +0.035 [+0.010, +0.062] | 70 / 105 | 0.010 | `agent_confirm_hotpot_confirm_paired.csv` |
| hotpot_confirm2 | 1000 | 0.553 -> 0.562 | +0.009 [-0.020, +0.038] | 100 / 109 | 0.580 | `agent_confirm_hotpot_confirm2_paired.csv` |
| bridge questions, both | 1588 |  | +0.032 [+0.010, +0.053] |  | 0.006 | `agent_confirm_hotpot_pooled_paired.csv` |
| comparison questions, both | 412 |  | -0.015 [-0.053, +0.027] |  | 0.550 | `agent_confirm_hotpot_pooled_paired.csv` |

The agent answers more questions exactly right than the ircot chosen for it,
by a narrow margin, at about 2.7 times the model calls. The margin is exact
match only (F1 does not separate), it is on bridge questions, and it is
mostly the first thousand: on hotpot_confirm2 alone the two are level. Of its
lead over ircot with the same answer step (P2), about two thirds is what
paragraph titles in ircot's read close (P1). Not shown: a gain on
comparison questions, beyond hotpot, or with another reader; equal compute is
the next test, for one way of spending ircot's calls only.

| descriptive, both folds | n | EM | diff [95% CI] | lost / won | p | calls |
|---|---|---|---|---|---|---|
| 4 Nov agent vs ircot as first run (A0 vs I) | 2000 | 0.478 -> 0.514 | +0.036 [+0.017, +0.056] | 162 / 234 | 0.0003 | 2.8 -> 7.3 |
| ircot: titles and B6 vs the guard alone (IT vs IG) | 2000 | 0.490 -> 0.531 | +0.041 [+0.025, +0.057] | 86 / 168 | < 1e-4 | 2.8 -> 2.9 |
| ircot: B6 alone vs the guard alone (IB6 vs IG) | 2000 | 0.490 -> 0.491 | +0.002 [-0.001, +0.004] | 2 / 5 | 0.453 | 2.8 -> 2.9 |

At about the same number of calls (`docs/preregistration_4.md`, written before
its runs, on the same 2000 questions): ircot voted over its greedy chain and
two chains sampled at temperature 0.7, against the same round 4 agent. M1 is
its one test at 0.05; the other rows are descriptive. From
`results/agent_calls_hotpot_{pooled,confirm,confirm2}_paired.csv`, with M1's
exact p recomputed from the runs' `_qa.csv` files:

| test | comparison | n | EM | diff [95% CI] | lost / won | p | F1 diff [95% CI] | calls | file |
|---|---|---|---|---|---|---|---|---|---|
| M1 | round 4 agent vs ircot voted over three chains (V3) | 2000 | 0.531 -> 0.553 | +0.021 [+0.003, +0.040] | 167 / 210 | p 0.030 | +0.011 [-0.006, +0.028] | 8.6 -> 7.8 | `agent_calls_hotpot_pooled_paired.csv` |
| M1, hotpot_confirm |  | 1000 | 0.512 -> 0.544 | +0.032 [+0.007, +0.059] | 71 / 103 | p 0.018 | +0.019 [-0.003, +0.043] | 8.6 -> 7.8 | `agent_calls_hotpot_confirm_paired.csv` |
| M1, hotpot_confirm2 |  | 1000 | 0.551 -> 0.562 | +0.011 [-0.017, +0.039] | 96 / 107 | p 0.483 | +0.004 [-0.022, +0.029] | 8.6 -> 7.7 | `agent_calls_hotpot_confirm2_paired.csv` |
| M1, bridge questions |  | 1588 |  | +0.030 [+0.008, +0.052] |  | p 0.008 |  |  | `agent_calls_hotpot_pooled_paired.csv` |
| M1, comparison questions |  | 412 |  | -0.010 [-0.051, +0.032] |  | p 0.728 |  |  | `agent_calls_hotpot_pooled_paired.csv` |
| the vote (V3) vs ircot's greedy chain (IT) | descriptive | 2000 | 0.531 -> 0.531 | +0.001 [-0.005, +0.006] | 15 / 16 | p 1.000 | +0.002 [-0.003, +0.007] | 2.9 -> 8.6 | `agent_calls_hotpot_pooled_paired.csv` |
| sampled chain, seed 1, vs IT | descriptive | 2000 | 0.531 -> 0.521 | -0.010 [-0.020, +0.000] | 63 / 43 | p 0.065 | -0.008 [-0.017, +0.001] | 2.9 -> 2.9 | `agent_calls_hotpot_pooled_paired.csv` |
| sampled chain, seed 2, vs IT | descriptive | 2000 | 0.531 -> 0.537 | +0.006 [-0.004, +0.017] | 50 / 63 | p 0.259 | +0.004 [-0.005, +0.014] | 2.9 -> 2.9 | `agent_calls_hotpot_pooled_paired.csv` |

M1 holds as narrowly as P1, with fewer calls on the agent's side, again on
exact match only, on bridge questions and mostly in the first thousand. It is
not a second confirmation of P1: the agent and the questions are the same,
and the vote is ircot's greedy answer on nearly every question. The vote buys
ircot nothing. EM by whether the three chains agree (from the vote's
`n_answers` column in `results/hybrid_ircot_guard_titles_unsup_vote3_hotpot_{confirm,confirm2}_qa.csv`):

| questions | n | EM, V3 | EM, agent | lost / won |
|---|---|---|---|---|
| the three chains give one answer | 1646 | 0.587 | 0.580 | 134 / 122 |
| they do not | 354 | 0.271 | 0.427 | 33 / 88 |

The agent is level where the chains agree and ahead where they do not. That
split is read after the test, and it does not say why the agent leads there.
Other ways of spending ircot's calls are not tested.

Where the wrong answers are, by where the gold string was (an exact
per-sentence string test, so "read" is a lower bound):

| fold | run | n | EM | wrong | string read | retrieved, not kept | never retrieved | yes/no gold | yes/no reply, span gold | calls | file |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hotpot_confirm | round 4 agent | 1000 | 0.544 | 456 | 316 | 72 | 59 | 9 | 4 | 7.8 | `agent_confirm_hotpot_confirm_losses.csv` |
| hotpot_confirm | 4 Nov agent | 1000 | 0.502 | 498 | 321 | 111 | 57 | 9 | 81 | 7.3 | `agent_confirm_hotpot_confirm_losses.csv` |
| hotpot_confirm2 | round 4 agent | 1000 | 0.562 | 438 | 306 | 78 | 43 | 11 | 3 | 7.7 | `agent_confirm_hotpot_confirm2_losses.csv` |
| hotpot_confirm2 | 4 Nov agent | 1000 | 0.526 | 474 | 292 | 127 | 45 | 10 | 76 | 7.2 | `agent_confirm_hotpot_confirm2_losses.csv` |

Where it loses, read from the same runs' traces after the confirmation
landed (`docs/plan.md`, Stage 6b, "From the traces", 4 to 7 Dec). These are
counts, not tests: none was preregistered, many were read, and some
difference of this size was to be expected among them by chance. Shares are
of the round 4 agent's wrong answers (Wilson intervals; the held-out column
pools hotpot_confirm and hotpot_confirm2; explore and held out are different
questions, so the difference has a Newcombe interval, not a paired one).
From `results/agent_heldout_hotpot_shares.csv`:

| count (round 4 agent) | explore, n=500 | held out, n=2000 | held out - explore [95% CI] |
|---|---|---|---|
| string read, of wrong | 149/212 0.703 [0.638, 0.760] | 622/894 0.696 [0.665, 0.725] | -0.007 [-0.072, +0.064] |
| retrieved, not kept, of wrong | 32/212 0.151 [0.109, 0.205] | 150/894 0.168 [0.145, 0.194] | +0.017 [-0.042, +0.066] |
| never retrieved, of wrong | 28/212 0.132 [0.093, 0.184] | 102/894 0.114 [0.095, 0.137] | -0.018 [-0.074, +0.027] |
| the gold in another form or a span of it, of string read | 72/149 0.483 [0.404, 0.563] | 289/622 0.465 [0.426, 0.504] | -0.019 [-0.107, +0.070] |
| a reply in no retrieved sentence, of string read | 2/149 0.013 [0.004, 0.048] | 44/622 0.071 [0.053, 0.094] | +0.057 [+0.019, +0.082] |
| decided at the last lookup's keep step, of dropped | 27/32 0.844 [0.682, 0.931] | 133/150 0.887 [0.826, 0.928] | +0.043 [-0.064, +0.209] |
| that lookup asked about something else, of dropped | 23/32 0.719 [0.546, 0.844] | 98/150 0.653 [0.574, 0.725] | -0.065 [-0.214, +0.121] |
| some lookup came back with the gold, of wrong | 27/212 0.127 [0.089, 0.179] | 112/894 0.125 [0.105, 0.149] | -0.002 [-0.058, +0.043] |

Held out the wrong answers sit where they sat on explore. The one count that
moves is a final reply written in no retrieved sentence (the plan reads
these by hand: replies the B6 guard sent to a second read, many of them the
gold in a form the text does not write).

Bridge questions by the shape of the plan the agent wrote before any lookup
ran (EM with Wilson intervals from the shares file; never retrieved and the
other wrong answers from `results/agent_misses_hotpot_heldout_shape.csv`):

| bridge plan | EM, explore | EM, held out | never retrieved, held out | other wrong, held out |
|---|---|---|---|---|
| one lookup | 72/127 0.567 [0.480, 0.650] | 235/504 0.466 [0.423, 0.510] | 70/504 0.139 | 199/504 0.395 |
| parallel lookups | 52/102 0.510 [0.414, 0.605] | 209/389 0.537 [0.488, 0.586] | 15/389 0.039 | 165/389 0.424 |
| a chain (#k) | 97/175 0.554 [0.480, 0.626] | 402/695 0.578 [0.541, 0.615] | 14/695 0.020 | 279/695 0.401 |

Held out, plans of a single lookup are the weakest shape, and the gap to
chains is all in answers never retrieved; outside those the shapes lose
about as often. In every located one-lookup miss the other gold paragraph
was retrieved, and in most of them no lookup, search or question named the
answer's paragraph (at most a lookup's answer did). The
model picks the shape, so this is not what a chain would have done on the
same questions.

The comparison questions held out, by what the gold is, the agent against
ircot G+titles+B6 on the same ids (`results/agent_comparisons_hotpot_heldout_kinds.csv`):

| comparison kind | n | EM, IT -> agent | diff [95% CI] | lost / won | p | both gold paragraphs read, agent / IT |
|---|---|---|---|---|---|---|
| yes / no | 121 | 0.860 -> 0.835 | -0.025 [-0.083, +0.041] | 9 / 6 | 0.607 | 0.843 / 0.975 |
| the gold is a compared thing named in the question | 175 | 0.766 -> 0.754 | -0.011 [-0.086, +0.063] | 23 / 21 | 0.880 | 0.823 / 1.000 |
| the gold is a compared thing written out in full | 47 | 0.043 -> 0.043 | 0.000 [+0.000, +0.000] | 0 / 0 | 1.000 | 0.723 / 1.000 |
| another attribute | 69 | 0.377 -> 0.362 | -0.015 [-0.101, +0.087] | 6 / 5 | 1.000 | 0.855 / 0.986 |

The agent and ircot are level in every kind, and the long kind is a floor
for both under exact match.

Where the confirmation's paired totals were won and lost, by the place the
losing side lost each answer (the same string test; a won answer is placed
where the base lost it, a lost one where the arm lost it;
`results/agent_moves_confirm_hotpot_by_place.csv`, `docs/plan.md`, "From
the traces", 10 Dec). ircot keeps no notebook, so against ircot the agent
can lose to dropped and never win from it:

| pair (arm against base) | n | won / lost | net | string read: won / lost (net) | retrieved, not kept: won / lost (net) | never retrieved: won / lost (net) | yes/no gold: won / lost (net) |
|---|---|---|---|---|---|---|---|
| P1, held out | 2000 | 214 / 170 | +44 | 168 / 105 (+63) | 0 / 31 (-31) | 40 / 25 (+15) | 6 / 9 (-3) |
| P2, held out | 2000 | 242 / 119 | +123 | 190 / 74 (+116) | 0 / 20 (-20) | 44 / 17 (+27) | 8 / 8 (+0) |
| P3, held out | 2000 | 106 / 28 | +78 | 54 / 17 (+37) | 46 / 5 (+41) | 5 / 4 (+1) | 1 / 2 (-1) |
| 4 Nov agent vs ircot, held out | 2000 | 234 / 162 | +72 | 191 / 88 (+103) | 0 / 49 (-49) | 35 / 16 (+19) | 8 / 9 (-1) |
| P1, explore | 500 | 55 / 41 | +14 | 44 / 28 (+16) | 0 / 8 (-8) | 11 / 4 (+7) | 0 / 1 (-1) |

The lead over the ircot chosen for it is a better read from a short
notebook, with a part of it paid back in answers retrieved and not kept,
and a smaller retrieval gain from the lookups' own searches on top. Rounds
1 to 4 (P3) take from dropped and the read alike and lose little anywhere.
A place says where an answer was lost, not why the other side got it.

Where P1 is decided in the read, what each side read, for the questions
on which both read a sentence with the gold string
(`results/agent_against_p1_hotpot_{heldout,explore}_groups.csv`; "every
gold sentence" is HotpotQA's supporting facts, which a read can do
without):

| fold | group (string read by both) | n | sentences read, agent / ircot | every gold sentence read, agent | every gold sentence read, ircot |
|---|---|---|---|---|---|
| held out | agent wrong, ircot right | 105 | 5.9 / 13.5 | 55/105 0.524 | 85/105 0.810 |
| held out | agent right, ircot wrong | 168 | 4.8 / 13.1 | 106/168 0.631 | 134/168 0.798 |
| held out | both wrong | 479 | 5.6 / 13.0 | 328/479 0.685 | 389/479 0.812 |
| held out | both right | 772 | 4.9 / 13.4 | 508/772 0.658 | 672/772 0.870 |
| explore | agent wrong, ircot right | 28 | 5.4 / 12.9 | 18/28 0.643 | 25/28 0.893 |
| explore | agent right, ircot wrong | 44 | 5.8 / 13.3 | 30/44 0.682 | 32/44 0.727 |
| explore | both wrong | 113 | 5.6 / 13.0 | 77/113 0.681 | 95/113 0.841 |
| explore | both right | 189 | 4.6 / 13.3 | 126/189 0.667 | 168/189 0.889 |

Held out, lost against both right: -0.134 [-0.234, -0.035] (Newcombe;
different questions). Some lookup came back with the gold on 28 of the 105
lost, and on 87 the agent's wrong reply is in a sentence ircot read as well
(`results/agent_against_p1_hotpot_heldout_kind.csv`).

Held out the agent's read misses a gold sentence more often on the
questions it loses than where both are right; on explore it does not. The
groups are different questions, so this may be harder questions and not
its cause, and it is one of many counts read after the tests.

How it was chosen (development folds: hotpot explore, positions 0-499 of
dev, and train_hard; every number here was chosen on the folds it is
measured on, so these are not results):

| comparison | folds | n | EM | diff [95% CI] | lost / won | p | calls | file |
|---|---|---|---|---|---|---|---|---|
| 4 Nov main agent vs ircot | explore | 500 | 0.486 -> 0.540 | +0.054 [+0.018, +0.088] | 28 / 55 | 0.004 | 2.8 -> 7.2 | `agent_dev_hotpot_explore_paired.csv` |
| round 4 agent vs round 3 agent | explore + train_hard | 1000 | 0.548 -> 0.556 | +0.008 [+0.000, +0.016] | 4 / 12 | 0.077 | 7.8 -> 7.8 | `agent_dev4_both_hotpot_pooled_paired.csv` |
| round 4 agent vs ircot G+titles+B6 (the confirmation's ircot) | explore + train_hard | 1000 | 0.527 -> 0.556 | +0.029 [+0.001, +0.056] | 83 / 112 | 0.045 | 2.9 -> 7.8 | `agent_dev4_vs_ircot_hotpot_pooled_paired.csv` |
| round 4 agent vs ircot G+B6 (same answer step) | explore + train_hard | 1000 | 0.498 -> 0.556 | +0.058 [+0.033, +0.083] | 51 / 109 | < 1e-4 | 2.9 -> 7.8 | `agent_dev4_vs_ircot_hotpot_pooled_paired.csv` |
| agent with B11 vs round 4 agent | explore + train_hard | 1000 | 0.556 -> 0.566 | +0.010 [+0.001, +0.020] | 7 / 17 | 0.064 | 7.8 -> 7.8 | `agent_dev6_hotpot_pooled_paired.csv` |
| agent with B10 and B11 vs round 4 agent | explore + train_hard | 1000 | 0.556 -> 0.573 | +0.017 [+0.005, +0.029] | 10 / 27 | 0.008 | 7.8 -> 8.5 | `agent_dev6_hotpot_pooled_paired.csv` |
| ircot with B11 vs ircot G+titles+B6 | explore + train_hard | 1000 | 0.527 -> 0.521 | -0.006 [-0.016, +0.004] | 16 / 10 | 0.327 | 2.9 -> 2.9 | `ircot_dev6_hotpot_pooled_paired.csv` |
| agent with B10 and B11 vs ircot G+titles+B6 | explore + train_hard | 1000 | 0.527 -> 0.573 | +0.046 [+0.019, +0.073] | 75 / 121 | 0.001 | 2.9 -> 8.5 | `ircot_dev6_hotpot_pooled_paired.csv` |
| agent with B10 and B11 vs ircot with B11 | explore + train_hard | 1000 | 0.521 -> 0.573 | +0.052 [+0.024, +0.080] | 73 / 125 | 0.0003 | 2.9 -> 8.5 | `ircot_dev6_hotpot_pooled_paired.csv` |

The last five rows are rounds 5 and 6 (B10 and B11, described below), the
agent as it stands: a point or two over the round 4 agent on the folds both
changes were chosen on, and ahead of ircot with or without B11, which leaves
ircot itself level on hotpot. The agent with B10 and B11 has no confirmation
run; preregistration 4 tested the round 4 agent.

| agent | fold | n | EM | wrong | string read | retrieved, not kept | never retrieved | yes/no gold | calls | file |
|---|---|---|---|---|---|---|---|---|---|---|
| round 4 | explore | 500 | 0.576 | 212 | 149 | 32 | 28 | 3 | 7.7 | `agent_dev4_both_hotpot_explore_losses.csv` |
| with B10 and B11 | explore | 500 | 0.590 | 205 | 152 | 32 | 20 | 1 | 8.5 | `agent_dev6_hotpot_explore_losses.csv` |
| round 4 | train_hard | 500 | 0.536 | 232 | 167 | 36 | 28 | 1 | 7.9 | `agent_dev4_both_hotpot_train_hard_losses.csv` |
| with B10 and B11 | train_hard | 500 | 0.556 | 222 | 166 | 32 | 23 | 1 | 8.5 | `agent_dev6_hotpot_train_hard_losses.csv` |

Beyond hotpot, exploration only. The round 4 agent and the confirmation's
ircot were run unchanged on 500 exploration questions of musique and of 2wiki
(N1, chains up to four on both sides, Holm over the two datasets), and then
two changes (B10, a second planning step after a one-lookup plan; B11, a
compare read for questions that read as comparisons) were chosen on 2wiki
explore and the two hotpot development folds. Nothing in this table is
confirmed, and the 2wiki rows are on questions the changes were chosen on:

| comparison | fold | n | EM | diff [95% CI] | lost / won | p | calls | file |
|---|---|---|---|---|---|---|---|---|
| round 4 agent vs ircot G+titles+B6 (N1) | musique_explore | 500 | 0.258 -> 0.324 | +0.066 [+0.028, +0.104] | 31 / 64 | Holm p 0.002 | 3.7 -> 8.9 | `n1_musique_explore_paired.csv` |
| round 4 agent vs ircot G+titles+B6 (N1) | 2wiki_explore | 500 | 0.430 -> 0.468 | +0.038 [-0.002, +0.078] | 43 / 62 | Holm p 0.079 | 3.2 -> 9.0 | `n1_2wiki_explore_paired.csv` |
| ircot with B11 vs ircot | 2wiki_explore | 500 | 0.430 -> 0.488 | +0.058 [+0.030, +0.088] | 15 / 44 | p 0.0002 | 3.2 -> 3.2 | `ircot_dev6_2wiki_explore_paired.csv` |
| agent with B10 and B11 vs ircot with B11 | 2wiki_explore | 500 | 0.488 -> 0.574 | +0.086 [+0.050, +0.122] | 23 / 66 | p < 1e-4 | 3.2 -> 10.1 | `ircot_dev6_2wiki_explore_paired.csv` |
| agent with B10 and B11 vs the round 4 agent | 2wiki_explore | 500 | 0.468 -> 0.574 | +0.106 [+0.074, +0.138] | 9 / 62 | p < 1e-4 | 9.0 -> 10.1 | `agent_dev6_2wiki_explore_paired.csv` |

On musique the agent is ahead of ircot on questions neither was tuned on; on
2wiki the first run shows no difference, and the lead there comes with the
changes chosen on it. No musique confirmation run is committed.

## Plots

- `results/hybrid_ircot_hotpot_confirm_2x2.png`
- `results/bm25_hotpot_confirm_2x2.png`
- `results/hotpot_confirm_decomposition.png`
- `results/hybrid_ircot_hotpot_confirm_per_hop.png`
- `results/hybrid_ircot_musique_confirm_per_hop.png`
- `results/pareto.png`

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

<!-- files read: hotpot_confirm_decomposition.csv, 2wiki_confirm_decomposition.csv, interventions_hotpot_confirm_paired.csv, interventions_musique_confirm_paired.csv, interventions_2wiki_confirm_paired.csv, agent_dev_hotpot_explore_paired.csv, agent_dev4_both_hotpot_pooled_paired.csv, agent_dev4_vs_ircot_hotpot_pooled_paired.csv, agent_dev6_hotpot_pooled_paired.csv, ircot_dev6_hotpot_pooled_paired.csv, agent_dev4_both_hotpot_explore_losses.csv, agent_dev6_hotpot_explore_losses.csv, agent_dev4_both_hotpot_train_hard_losses.csv, agent_dev6_hotpot_train_hard_losses.csv, agent_confirm_hotpot_pooled_paired.csv, hybrid_ircot_guard_titles_unsup_hotpot_confirm_qa.csv, hybrid_ircot_guard_titles_unsup_hotpot_confirm2_qa.csv, orchestrator_guard_wide_unsup_keepans_thin_hotpot_confirm_qa.csv, orchestrator_guard_wide_unsup_keepans_thin_hotpot_confirm2_qa.csv, hybrid_ircot_guard_unsup_hotpot_confirm_qa.csv, hybrid_ircot_guard_unsup_hotpot_confirm2_qa.csv, orchestrator_hotpot_confirm_qa.csv, orchestrator_hotpot_confirm2_qa.csv, agent_confirm_hotpot_confirm_paired.csv, agent_confirm_hotpot_confirm2_paired.csv, agent_confirm_hotpot_confirm_losses.csv, agent_confirm_hotpot_confirm2_losses.csv, agent_heldout_hotpot_shares.csv, agent_misses_hotpot_heldout_shape.csv, agent_comparisons_hotpot_heldout_kinds.csv, agent_moves_confirm_hotpot_by_place.csv, agent_against_p1_hotpot_heldout_groups.csv, agent_against_p1_hotpot_explore_groups.csv, agent_against_p1_hotpot_heldout_kind.csv, agent_calls_hotpot_pooled_paired.csv, hybrid_ircot_guard_titles_unsup_vote3_hotpot_confirm_qa.csv, hybrid_ircot_guard_titles_unsup_vote3_hotpot_confirm2_qa.csv, agent_calls_hotpot_confirm_paired.csv, agent_calls_hotpot_confirm2_paired.csv, musique_confirm_decomposition.csv, confirm_prereg.csv, interventions_hotpot_confirm_summary.csv, interventions_musique_confirm_summary.csv, interventions_2wiki_confirm_summary.csv, hotpot_stop_audit_summary.csv, musique_stop_audit_summary.csv, hotpot_arms_routed.csv, musique_mac_arms_routed.csv, 2wiki_arms_routed.csv, arms_foldsplit/musique_mac_arms_routed.csv, hybrid_ircot_hotpot_confirm_qa.csv, hybrid_ircot_k20_hotpot_confirm_qa.csv, reader_ctx_hotpot_confirm_paired.csv, orchestrator_mem_hotpot_explore_paired.csv, orchestrator_mem2_hotpot_explore_paired.csv, agent_memory/build_summary2.csv, n1_musique_explore_paired.csv, n1_2wiki_explore_paired.csv, ircot_dev6_2wiki_explore_paired.csv, agent_dev6_2wiki_explore_paired.csv -->
