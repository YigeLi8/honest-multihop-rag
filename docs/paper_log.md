# Paper log

One entry per paper that changes what this repo should do or cite. Newest
first. Short: what it does, what it means here.

## 2027-01-01

New and cross listings read (cs.IR, cs.CL and cs.AI, 258 distinct ids
without replacements, none already logged); every title screened, 20
abstracts read, one body (HTML). Left out: model notes ignored under their
original <think> tags (2612.50702; a reasoning-model template effect, and
the reader here writes no private notes, though it is a reminder that B1's
notes line was one wording of many), a modular retrieve-expand-decide
design for conversation memory (2612.51072), a single sentence of earlier
inter-agent context moving a scorer (2612.51184), state-machine tool plans
where the 7B model's plans were valid but wrong (2612.49260), and 14
others.

- 2026, GainRank: Marginal-Gain Reranking for Deep-Research Agents (arXiv
  2612.49492). Reranks each search by what a candidate adds beyond the
  documents the agent has already visited, with a small cross-encoder
  trained on gold-free gain labels from a larger model's relevance and
  coverage judgments. +7.0 and +8.0 points of answer accuracy on
  InfoSeek-Eval and BrowseComp-Plus over no reranking, with fewer agent
  steps, and it surfaces unvisited gold documents earlier, which helps
  most under small turn budgets. For this work: the never-retrieved count
  (24 Dec) found the second search asks about the same thing whether the
  answer ends right or not, and round 1 that the second search adds 0.26
  gold and 0.75 other sentences. As far as I can read the code, a
  lookup's second search ranks the pool afresh and the seen ids go only
  into the memory features, so a marginal-gain reading of it (hold back
  what the lookup was already shown) is open here and cheap to try on
  the Mac, without a trained reranker. Their setting is open-web search
  with long budgets; in a 41-sentence pool the room is smaller, and 12 of
  the 14 partly retrieved questions already had a neighbour of the
  answer sentence retrieved.

- 2026, SCOPE: Answer-Space-Guided Information Acquisition for LLM Agents
  (arXiv 2612.50002). Separates two errors final accuracy hides: answering
  before the evidence suffices and asking after the answer is clear. A
  solver keeps the answers still consistent with the evidence and the
  agent stops when one is left; replacing the model's own stop with that
  test adds 41 to 61 points of evidence-supported completion on a logic
  task. For this work: the same two errors are what Part A's stop audit
  and the 30 Dec count measure on open QA, where no solver can enumerate
  the answers. It supports reporting "right and supported" beside EM, and
  says the planner's DONE is the decision to test, which the 30 Dec count
  reached too; it offers no stop rule that transfers to text.

- 2026, Decision instability beyond retrieval metrics in consolidated agent
  memory (arXiv 2612.49782). The same experiences stored raw or
  consolidated give the same Hit@3 (87.06%) and nearly the same accuracy,
  but decisions change between the two more than between repeats of one
  (+5.24 points of disagreement), concentrated on a reproducible subset.
  2612.50504 finds the same in multimodal memory (raw frames +0.6 points
  of accuracy, 20.8% of answers flipped, 76.5% of the flips cancelling).
  For this work: the memory gates here were read by paired won / lost on
  identical ids, which shows this churn where a mean would not, and the
  closed gates' discordant counts can be cited as the same finding on
  retrieval memory: a flat mean over many moved answers.

- 2026, Before Declaring a Winner in LLM Evaluation: The Power Limits of
  Two Aggregate Scores (arXiv 2612.50984). Bounds the power of any test
  that uses only the two success totals and shows exact McNemar on the
  paired disagreements beats the bound in three archives; on SWE-bench
  Verified pairs the totals need 287 tasks to match a paired test on 160.
  They recommend reporting one disagreement count per planned pair. For
  this work: a citation for the ground rule (McNemar on identical ids,
  won / lost reported with every difference), which every table here
  already follows.

## 2026-12-31

New and cross listings read (cs.IR, cs.CL and cs.AI, 285 distinct ids
without replacements, none already logged); every title screened, 18
abstracts read, two bodies (HTML). Left out: run-to-run variance of coding
agents (2612.47484; this agent's runs repeat exactly, so its noise is the
questions, not the runs), who agents pay to verify in a simulated town
(2612.47323, the same finding as 2612.43858 on 29 Dec), a GraphRAG
benchmark for same-name entities (2612.48147, graph construction, which
nothing here does), and 15 others.

- 2026, LLM Agents Recover from Silent Tool Failures When Told or When
  They Know Better (arXiv 2612.47719). Fault injection in multi-step tool
  use: a tool returns a wrong value in its normal format and later tools
  accept it (the birth year of the wrong film star). On ToolHop, success
  with a named backup tool and no message is 44.9% on real tasks against
  5.5% on a copy with invented names (clean 87.6% and 81.5%), so most
  "recovery" is the model knowing the answer; a flag naming the wrong
  result wins back most of it on both. The body has a HotpotQA arm: 100
  bridge questions with their ten paragraphs, the answer in the searched
  paragraph swapped for a wrong value of the same kind, success 58.6%
  clean, 19.8% with the failure and no message, 57.4% with a flag. For
  this work: it is the wrong entity of the right kind handed to the next
  lookup (27 and 29 Dec), injected, and it says the cost of one is about
  two thirds of the questions it touches and that being told which answer
  is wrong recovers nearly all of it. So the check the 29 Dec count asked
  for is worth building only if it can say which answer, which the
  wording check could not. It also bears on any "the agent recovered from
  a wrong lookup" count here: on hotpot the 7B reader may know the
  answer, and Part A's closed-book control is the number to put beside
  it.

- 2026, When a Second Look Helps Tool-Using Agents: Timing and
  Information in Pre-Execution Checks (arXiv 2612.48948). Randomized
  checks on BFCL and tau-bench with five open models. A look at the call
  that would be the first error adds 9.5 to 13.5 points, a look after it
  -1.3 to +0.4. At exactly the wrong calls, a look that adds no
  information adds 3.0 points [0.7, 5.6] on Qwen3-8B, putting the right
  call there adds 38.9 [31.0, 47.0]; cues that can be deployed help when
  the environment would reject the call and not when a wrong call runs
  cleanly. Their check (a dry run, values found in no message, and a stop
  check asking whether everything requested was done) takes Qwen3-8B
  from 18.1% to 39.3%, mostly from the stop check. For this work: a
  wrong handoff here runs cleanly (the next lookup searches the wrong name
  and gets an answer), which is the case where none of their cues helped.
  Their provenance cue is close to B8 and the 27 Dec "backed" count (the
  answer held by a kept sentence), which on this agent holds for most
  wrong handoffs too. And their timing result says a check is worth its
  call at the first lookup of a chain, not after the final read has the
  wrong entity in front of it.

- 2026, A Stitch in Time: Can Small Models Catch LLM Agent Errors Before
  They Become Failures? (arXiv 2612.47830). A sub-million-parameter
  scorer reads the agent's own trace and flags an action before it runs;
  0.975 AUROC on 12,000 simulated episodes with injected errors and
  success 64.1% -> 77.6% acting on its alarms, but pretraining on
  simulated errors does not transfer to real traces, where feature models
  trained on real folds do better. For this work: the committed traces
  are real folds with outcomes, so a gold-free scorer of handoffs could
  be fit on train_hard and read on explore without a model call; their
  transfer result says the simulated route is not worth it. Not started;
  the 29 Dec features (in_lookup, in_question, type) are what such a
  scorer would begin from, and on explore they separate little.

- 2026, DECAF: Cost-based Dynamic Agentic Planning under Budget
  Constraints (arXiv 2612.47551). One budget over planning, execution and
  repair; replays 100 AppWorld decisions and finds replanning raises
  success by 12 points where the controller asks for it and by 1 where it
  continues. For this work: the same split as B10's follow-up after a
  lone lookup (30 Dec): 13 questions where the added lookup gave the
  answer and won 3, 19 where the first answer stood, 117 calls and none
  won. Their repair trigger is progress short of a prediction, which needs
  a prediction this agent does not make; it is a reason to cite, not a
  rule to copy.

- 2026, Can the Confidence of a Small Model Be Trusted? Comparing
  Confidence Estimators for Closed-Book QA (arXiv 2612.48809). Qwen3.5 at
  2B, 4B and 9B on 952 TriviaQA questions: verbalized confidence is
  "95" or "100" on almost everything (AUROC 0.59-0.67), sequence
  probability and agreement over ten samples reach 0.82-0.89, and
  whole-word containment matching is as good as NLI matching. For this
  work: the one gold-free signal for B10's stop (30 Dec: tell the 19 from
  the 13 before the added lookup runs) that a 7B reader on a Mac can give
  is the lookup answer's own probability, not a question to the planner;
  it costs a logprob read, not a call. Cited if that is tried.

- 2026, Learning Robust Long-Context Reasoning from Competitive Evidence
  (arXiv 2612.48128). Holding question, answer, gold evidence and its
  position fixed, swapping source distractors for passages that support a
  plausible wrong path costs 6.4-17.3 points across three models from 8K
  to 64K. For this work: the read with the string there and another answer
  is this agent's largest place, and the 29 Dec handoffs that pass are a
  wrong entity of the asked kind with a sentence behind it, which is what
  a competitive passage is. HotpotQA's distractors were chosen by bigram
  tf-idf, not to compete, so the losses counted here are a floor for
  harder pools; worth a line in Limitations.

- 2026, EviMap: Measured Evidence as Memory for Self-Improving LLM Agent
  Harnesses (arXiv 2612.48915). Retests 63 apparent harness fixes on
  OfficeQA: on the 23 where every earlier attempt had failed, the
  unedited harness still passes 31.9% of six new trials. A shared memory
  of task histories that judges overall gains apart from single fixes
  beats a harness-search baseline by 6.3 and 8.6 points. For this work:
  the argument for Stage 6b's rule (one change, a matched control on the
  same ids, chosen on explore and confirmed once) made from the other
  side: a fix read off the cases it was written for is mostly noise.
  Here greedy runs repeat exactly, so the noise is which questions, and
  the "by hand, 12" bounds written before each round are the same idea.
  Cite in the agent section.

- 2026, What Should LLM Agents Learn from Their Peers? Selective
  Experience Transfer with FLEET (arXiv 2612.48281). Successful peer
  demonstrations make agents worse than no memory when the peer's policy
  forbids what the agent may do (63 such errors in 112 Airline trials,
  16 after masking policy-dependent steps). For this work: one more case
  of experience that applies on its face and does not (the memory
  study's question), with a negative control of no memory; it belongs
  beside the five closed gates as related negative results.

- 2026, Better Pass@k, Worse Decisions: Identifiability and Auditing of
  Verifier-Guided Selection (arXiv 2612.48338). In fast-to-slow cascades
  a wrong candidate that passes verification exits early and blocks the
  fallback, so even an oracle reranker at k=32 can lose to k=1. For this
  work: B11's compare read is built that way, an answer that stands is
  final and B6's second look does not follow it. The 22 Dec count of the
  compare read's wrong answers is where this floor would show; cite it
  there.

## 2026-12-30

New and cross listings read (cs.IR, cs.CL and cs.AI, 279 distinct ids
without replacements, none already logged); every title screened, 22
abstracts read, three bodies (HTML). Left out: hop-aware search in spoken
QA (2612.46021, a trained policy against untrained baselines, search
counts reported and not matched), reading back what the reader says it
still needs (2612.46736, long-context, no compute-matched baseline), a
stale-state handoff study on reservation actions (2612.45789), a reranker
that finds more complete MuSiQue chains when asked for "needed" rather
than "relevant" passages (2612.45640, a side note there), and 18 others.

- 2026, TitleBridge: Recovering Missing Documents for Two-Hop Retrieval
  with Title Mentions (arXiv 2612.45681). After a hybrid retriever, scan
  the top three passages for exact page titles, rerank by mentions in both
  directions and reserve up to two of the ten slots for the linked pages.
  On 2363 MuSiQue questions over a pooled corpus, complete documents at
  ten +5.80 points [3.86, 8.07] over an in-pool title reranker, almost all
  on two-hop questions (39.95% -> 53.21%) and nothing at four hops;
  HotpotQA 86.38% -> 92.68% on 492 held-out questions. The controls are
  matched: dense and bm25 expansion adding the same number of pages with
  the same slot rule stay about 5 points behind, a title-permutation
  placebo falls below the base, and the expansion without reserved slots
  gains nothing (linked pages enter at median rank 97). Retrieval only,
  no reader. For this work: it is the "small evidence graph (title links
  over the pool)" that the plan still lists as open, done as retrieval
  with the controls the plan asked for, and should be cited there. For
  Stage 6b it reaches only part of what is left: of the agent's 20
  never-retrieved answers on explore (24 Dec), 4 are a retrieved
  paragraph's title and 14 an answer paragraph retrieved without its
  answer sentence, which a link to the paragraph does not fix; and in
  N3's corpus, where the agent searches 66,581 paragraphs, its finding
  that the gain stops after two hops is what a chain of three lookups
  would meet.

- 2026, Think Long, Read Once: Reasoning Models Still Pay for the Size of
  Their Input (arXiv 2612.46915). In four open reasoning models (Qwen3
  8B to 32B, Magistral 24B), adding candidate facts cuts accuracy on
  templated three-hop chains from 2WikiMultiHopQA by 10.4 to 24.0 points,
  and controls that match length and the target's position recover 9.4 to
  15.9 of them: the loss is from the number of distractors, not the
  length. A cache refresh on the rows mentioned mid-trace repairs most of
  the misreads. For this work: the length-matched control is the one the
  reader-context results lack. Stage 6b's agent reads better from a short
  notebook than ircot from 13 sentences (0.618 against 0.500 where the
  string is there), and the whole-pool read of 13 Dec was expected to be
  below the agent because five sentences in six are beside the point; the
  paper says that is the count of distractors and not the words, which a
  padded notebook of the same length would separate. One 7B reader here,
  not a reasoning model, so it is a reason to run that control, not a
  result to borrow.

- 2026, Real Returns, Misleading Lessons: Experience Mirage in Financial
  LLM Agents (arXiv 2612.45911). Six memory methods, three LLMs, three
  market datasets over several years: real experiences mislead both when
  they are written (a profitable trade remembered as a success though it
  earned less than doing nothing) and when they are reused (a good lesson
  lowering the next return, even with the agent checking that the
  conditions match). Models pick useful experiences when the rule for
  applying them is clear, and fail to in real markets; more reasoning does
  not help consistently. Trading, not QA, and the abstract gives no
  numbers. For this work: a negative result of the same kind as the five
  closed memory gates, and the same split (formation: an outcome credited
  without its counterfactual; reuse: applicability judged from the
  surface). Cite it beside the gates; it says nothing about QA itself.

## 2026-12-29

New and cross listings read (cs.IR, cs.CL and cs.AI, 631 distinct ids
without replacements, none already logged); every title screened, 13
abstracts read, two bodies (HTML). Left out: a capability-modular agent for
multi-document analytical QA (2612.44313, relative gains over its own
baselines, no matched control), agentic against vanilla RAG on Turkish tax
rulings (2612.42876, abstention, not multi-hop), what a retry should be
shown (2612.44839; B2's second read is shown neither the first reply nor
any reasoning, which is what it recommends), where a search agent should
search next (2612.42089, trained), and 9 others.

- 2026, Don't Summarize, Tether: Breaking Epistemic Decoupling in
  Long-Horizon Search Agents (arXiv 2612.44278). Reading trajectories of
  existing search agents, the authors find answers right without their
  supporting evidence and the right documents retrieved with a wrong
  answer, and name it epistemic decoupling. Two causes: summaries that
  drop qualifiers and bridge entities when passages are evicted (evidence
  evaporation), and judgments about a rejected candidate carried into the
  next one (hypothesis contamination). The fix keeps pointers to verbatim
  spans and resets verification state on a candidate switch; +20.35
  support F1 on MuSiQue-Ans and +32.99 accuracy on BrowseComp-Plus over
  the strongest baseline on one backbone. The decoupled cell is named and
  shown by example, not counted, and the comparisons are against
  baselines without matched budgets. For this work: the first half is the
  illusion cell of Part A under another name, and it should be cited
  beside it; Part A measures how large the cell is and what it is made of,
  which this paper does not. For Stage 6b: the main agent's notebook
  already keeps verbatim sentences rather than summaries, so evaporation
  in its sense is the dropped place (retrieved, not kept), and
  contamination is what the 27 Dec handoff count saw as a wrong entity
  handed on with a kept sentence behind it (63 of the 76 off-path
  handoffs). Their reset is on a candidate switch inside one context; the
  agent's subagents start fresh, so what crosses is only the #k answer.

- 2026, Noted, Not Checked: A Colleague's Answer Can End an LLM Agent's
  Search for Evidence (arXiv 2612.43858). When a colleague's note already
  states a result and the data sit behind a request, a false note cuts
  checking from 97% to 27% of runs (51% without permission to quote
  archived results), across seven models; runs that skip the data repeat
  the error almost always, runs that check rarely do (15 of 603). It is the
  result in the note that stops the search, not its framing; more
  reasoning effort helps some models only. Data analysis, not QA. For this
  work: a lookup that names #k is a subagent handed a colleague's answer,
  and the paper predicts it is searched about rather than questioned. That
  matches the traces (a wrong first answer is followed, not revisited) and
  argues that a handoff check would have to be a separate step that looks
  at the earlier lookup's evidence, not a line in the next lookup's
  prompt. It is also a caution for B10's follow-up, which reads the
  lookups' answers and decides DONE: the same note effect would make it
  stop on a wrong answer as readily as on a right one.

- 2026, Auditing RAG and Agent-Memory Evaluations with Measured Error
  Rates (arXiv 2612.43880). An audit with three tests run on a team's own
  questions: accuracy without documents, a panel of judges against the
  answer key, and the system against flat retrieval at equal tokens, each
  with its error rate measured on planted differences (with 200 questions
  a 10-point gain found in 97% to 100% of replicates). On Mem0 over 400
  LoCoMo questions, memory leads flat retrieval by 14 to 16 points at
  equal evidence tokens and trails it by 6 to 7 once flat retrieval also
  gets the tokens the memory spent being built. For this work: the closed
  book row and the paired tests already cover the first two; the third is
  the one this repo reports only as calls per question (main agent 7.2
  against 2.8 for ircot). A README sentence on the agent's margin should
  say it is not at equal cost, and ircot at a larger budget (more hops or
  sentences) is the equal-cost control a reviewer will ask for. It also
  backs reporting the memory gates as closed: a memory gain that vanishes
  at equal tokens is the same shape of result.

- 2026, Past Success Can Make Language Agents Overlook Relevant Memories
  (arXiv 2612.44139). On MultiWOZ, agents choose which of four past
  requests apply to a new one; relabelling an irrelevant request from
  failure to success, while it is still rejected, makes two model families
  drop an unchanged relevant request ten times as often as they add one,
  and moving a success label halves valid recommendations (72 to 36 of
  78). Showing outcomes only after selection restores 33 of 36. For this
  work: another negative result on outcome-labelled experience, for the
  related work of the memory study's five closed gates; the memories here
  carried outcomes into retrieval decisions, and this is a mechanism by
  which a label hurts even when the labelled item is rightly rejected.
  Nothing to run.

## 2026-12-25

New and cross listings read (cs.IR, cs.CL and cs.AI, 321 distinct ids
without replacements, none already logged); every title screened, 13
abstracts read, one body (HTML). Left out: clarification timing under a
fixed search budget (2612.41080, no model, ambiguous questions), a dual
triplet index in the same search engine (2612.40121; no end-to-end gain on
HotpotQA, where retrieval is near saturated, which N4's small expected
effect already assumes), local models on an M4 Pro Mac (2612.39960, short
tasks only), and 6 others.

- 2026, A Good Hunch: Search Agents Write Part of the Answer Before They
  See a Result (arXiv 2612.40000). 1,499 recorded sessions of four models
  on 75 everyday questions with a live search tool. The first queries,
  written before any result, hold a number from the gold answer in 34% to
  61% of sessions (chance 5% to 10%); the search hands back 99% of those
  and 92% of the numbers that are not in the gold, in all five forms the
  results were shown in, and 90% of the gold numbers an agent brought
  reach its answer. A number on over half the pages shown is gold 88% of
  the time, on a quarter or fewer 51%. Numbers only, everyday questions,
  live web. For this work: the main agent's plan is written before
  anything is read, and its lookups carry whatever the planner already
  believes into every search; a lookup that names the answer gets it
  handed back and its sentence kept, and the read and dropped places then
  credit retrieval with what the plan brought. That is the illusion cell's
  question asked one step earlier, and it is countable from the committed
  traces with no model: how often the planner's reply (and a B10
  follow-up) already holds the gold string, EM there against elsewhere,
  and for ircot the same test on its first query. Until that is counted,
  "the lookup found it" in Stage 6b means the lookup's searches returned
  it, not that the agent did not know it.

- 2026, State in Plain Words: How Language Reshapes Work Across LLM Agent
  Handoffs (arXiv 2612.40097). 360 tasks from six corpora; a stage writes
  a natural-language handoff and the next acts on it. Unwarranted shifts
  in a claim's status (a requirement to a suggestion, an open question to
  a conclusion) in 16.8% of single-step handoffs, and with every queried
  topic still recoverable, readers reverse 32.7% of the decisions they
  make from the full record. With the handoff text fixed, a plan written
  as a commitment is followed more often and accuracy barely moves. For
  this work: a subagent's one-line answer is the handoff, and the next
  lookup reads it through #k without the sentences behind it; the 23 Dec
  count (a wrong entity upstream pasted on, 8 of 32 dropped; 6 of 20 never
  retrieved on 24 Dec) is this effect measured as outcomes. It argues
  against B1-style notes as the fix (the final read was given the lookups
  and did not improve, round 1) and for counting, per pasted answer,
  whether its own lookup kept a sentence that holds it: a pasted answer
  with no kept sentence behind it is a status shift of the kind they
  count, and the traces hold both sides.

- 2026, Loop or Ask? Where Decision Models Should Spend Extra Compute
  (arXiv 2612.40766). Released looped decision models on three synthetic
  families with exact answers (priority rules, chains of links,
  FrozenLake) and ALFWorld. More loops mostly improve reading single
  facts; combining saturates. A decomposition that does the combining in
  code and leaves the model only lookups solves the rule task; sub-questions
  that themselves combine facts fail. Not retrieval and not multi-hop QA.
  For this work: the same line as Stage 6b's restating lookups (a lone
  lookup that asks the whole question, 79 of 131 one-lookup plans on 25
  Nov), from the other side: a lookup that still combines two facts is
  where a decomposition stops helping. It is a reason to read the restate
  test against the outcome per follow-up kind, not a result about this
  agent.

- 2026, GeoTENET: When Plans Meet Evidence in Geospatial Agentic
  Reasoning (arXiv 2612.39907). Planner, executor and a frozen reviewer
  that reads the plan, the selected tool results and the final answer and
  sends an error back either to re-execution (an action went wrong) or to
  replanning (the workflow was wrong); trained roles on 14,538 paired
  examples, review +7.10 points in their ablation. Geospatial tools, not
  text retrieval. For this work: B10's follow-up is a replanner that
  sees answers only and is asked only after one-lookup plans; their
  reviewer sees results and the final answer and separates the two kinds
  of error. The 23 Dec reading of the dropped (13 plans that never ask the
  last hop against 8 wrong entities upstream) is that same split counted
  by hand; it is prior art for a follow-up after any plan, which the plan
  treats as open, not evidence that it would pay at 7B with no training.

## 2026-12-23

New and cross listings read (cs.IR, cs.CL and cs.AI, 362 distinct ids
without replacements, none already logged); every title screened, 27
abstracts read, three bodies (HTML). Repeated errors in chat histories
(2612.35787, synthetic key lookups; Qwen2.5-7B follows two or three
agreeing wrong answers, and unlike the larger models follows them as
statements too, but a lookup chain here does not repeat an answer), LLM-free
entity walks with title anchors (2612.36692, Qwen2.5-7B reader on the
three sets, +6.40 EM, but over pooled corpora of 6k-12k passages, not one
question's pool; the title-link graph in the plan sits in the closed memory
stages), MAG (2612.37124, a reranker given the hop's query and not only the
question, the named-bridge result already logged from 2612.06892), a second
relevant passage lowering a reader's odds (2612.36181, single-hop) and 22
others read and left out.

- 2026, Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five
  QA Benchmarks (arXiv 2612.35738, ECIR 2027). The reader is held fixed
  and only its five passages vary: none, dense top-5 (NV-Embed-v2),
  HippoRAG 2, the strongest pipeline they could build (graph walk plus
  LLM-written queries, then a listwise pick of five from 35) and gold
  alone. The HippoRAG 2 cohorts of 1,000 questions over 6k-12k passage
  corpora, Qwen3.6-27B and Phi-4 readers (4-bit, greedy), strict and
  judge-verified F1, paired bootstrap, rules timestamped before the runs
  and one predeclared prediction reported as failed. On HotpotQA the best
  pipeline beats dense top-5 by 3.5 verified F1 [2.0, 5.0] (dense top-5
  already holds 94.4% of gold passages); on MuSiQue and 2Wiki by 18.9 and
  17.0. The split is by what the question leaves unnamed (gold passages
  whose title is not in the question): on the 1,495 of 5,000 questions
  that name all their evidence no set shows a gain, 2Wiki's comparison
  questions none against +33.3 on its compositional ones. Recall is 12.3
  points lower at middle hops than at either end of a chain [8.5, 16.3]
  (called exploratory), and a
  complete chain is retrieved about as often as the product of per-hop
  recalls predicts (within 2.7 points). Of the best pipeline's strict-F1
  loss, answer form and doubtful references take 17.6 to 36.7 points per
  set against 0 to 7.6 for reader error (30 labelled cases a set,
  descriptive); 26% to 37% of questions are
  missed by every rung, gold included. Excluding questions whose
  reference a judge rejected after seeing an answer drawn from one
  pipeline's context shrank a gold gap from 9.6 to 3.1 F1; their audit
  shows the judges only the question, references and gold passages.
  For this work: the unnamed count is a model-free column I can add to
  every per-question row from the pool titles, and it says where each
  change should act. Re-planning and the DONE/NEXT step should gain
  only where a hop is unnamed; the comparison read should gain on
  questions that name both sides, where retrieval has nothing left to
  give. A planner change that gains on fully named questions is acting
  through the read, not the plan. The product test measures errors
  carried down a chain, which I do not count yet: for the main agent, how
  often a lookup and the #k lookup filled from it both hit, against the
  product of their hop-aligned recalls, and the #k lookup's hit rate after
  a miss on the one it fills from, counted from the traces with no model.
  And the read place (gold string read, wrong answer) needs their split
  before it is called a reading failure: some of it is answer form EM does
  not credit, and any filter on doubtful references must be the
  prediction-independent kind, never one that saw the agent's answers.
  Their corpora are pooled, not per-question distractor pools, and their
  readers are 14B and 27B, so the sizes do not carry over; the
  stratification and the two audits do. Cite in the measurement study
  beside the shortcut bucket, and in the agent write-up where gains are
  broken down by question type.

## 2026-12-22

New and cross listings read (cs.IR, cs.CL and cs.AI, 735 distinct ids
without replacements, none already logged); every title screened, 24
abstracts read, two bodies (HTML). Rashomon Recall (2612.34986, wrong
answers of conversational memories split into not found, not kept and
misread, the split already cited from 2611.30243 and 2612.02456; all the
needed text was in the prompt for 64% of one memory's wrong answers, and
in a preregistered ablation only the reranker moved accuracy), MARGENT
(2612.33775, commit or delegate to a sub-agent, scored on MMLU-Pro and
AQuA-RAT, not retrieval), evidence-gated memory for multimodal agents
(2612.32088), a one-query budget across two-step questions (2612.34841)
and 20 others read and left out.

- 2026, Reinforcing Memory-Based Search Agents via Retained-State Credit
  Assignment (arXiv 2612.34425). A search agent that writes a compact
  memory after every search and starts the next turn from the question
  and that memory alone (the MemSearcher setup). Each memory write is
  rewarded by the change in answerability: the length-normalized
  log-likelihood of the gold answer under a frozen copy of the same model,
  given the question and the new memory, minus the same given the old
  one. Seven QA sets, Qwen2.5-3B and 7B, at most 20 turns. Average EM
  45.41 against 43.44 at 3B and 48.89 against 47.86 at 7B (table figures;
  the text quotes the baseline as 43.8 and 48.9). At 7B the multi-hop sets
  do not move: HotpotQA 49.49 against 49.56, MuSiQue 24.49 against 24.41,
  2Wiki 49.13 against 48.52. On 1,152 HotpotQA, 2Wiki and MuSiQue
  questions the share of writes that raise answerability goes from 46.4%
  to 51.4%, so about half the writes are still neutral or harmful after
  training. No seeds, no intervals, and the corpus and passages per search
  are not named. Their example of a bad write keeps The Eagle (2011) in
  place of The Mountain Eagle (1926), a nearby entity substituted at write
  time. For this work: the memory write is my keep step, and their failure
  is the dropped cell (retrieved and not kept, 62 questions for the main
  agent before any change, EM 0.048 on them). Their measure needs no
  training and could be computed from my traces with the 7B model alone:
  for each lookup, the gold likelihood given the question and the notebook
  before and after its keep, which would count per lookup what the string
  tests in From the traces count by place (the lookup at which the
  notebook stops getting closer to the answer, and whether a wrong earlier
  answer pasted in by #k or a keep that skipped the right sentence came
  first). It reads the gold, so it is a diagnostic and never an arm.
  Training the write directly against this signal leaves a 7B model level
  on HotpotQA and MuSiQue, which lowers what a prompt change to the keep
  step should be expected to buy. Cite beside 2612.25581 and 2612.28085 in
  the paragraph on what the final read is given.

## 2026-12-21

New and cross listings read (cs.IR, cs.CL and cs.AI, 341 distinct ids
without replacements, none already logged); every title screened, 13
abstracts read, three bodies (HTML). Distributed-knowledge discussion games
(2612.30367, story and genre games, not retrieval), date-swap tests for
conversational memory rerankers (2612.30091), matched-trace fault location
(2612.30344) and speculative staged RAG (2612.30830) read and left out with
nine others.

- 2026, AICC Bench: Do Full-Duplex Assistants Search When Needed and
  Deliver Correct Answers in Time? (arXiv 2612.30293). Each search
  decision is labelled by whether the results already delivered contain
  the quotations the question needs. Replaying the same web follow-ups
  over different retrieval histories, one more search raises a text
  reader's accuracy by 36 points when the earlier results lack the
  evidence and by under one point when they hold it; of 1,151 searches on
  follow-ups citing an earlier source, 605 were made while the evidence
  was still missing, and each of three assistants skips retrieval on more
  than a fifth of the questions with evidence missing. For this work: the
  value of searching again is conditional on what is already held, and
  the agent's second search is not (89% of lookups search twice before
  any round, the second adding 0.26 gold and 0.75 other sentences; B3,
  one search per lookup, not kept). Their split can be counted here from
  the traces with no model: lookups whose first keep already holds the
  string their own answer came from, against those where it does not,
  and what the second search added on each. Cite in the paragraph on
  when the agent should stop searching.

- 2026, Branch where it Matters: Adaptive Beam Search for Efficient
  Agentic Search (arXiv 2612.30423). Beam variants for search agents
  (HLE, BrowseComp, GAIA, SimpleQA; Qwen3.5-397B, Qwen3.5-35B and a
  closed model), chosen on a tuning set and read on separate questions.
  Sampling candidates until enough distinct actions exist matches
  standard beam at 0.2 times the tokens; one verification branch at the
  first answer, which checks it with the agent's own tools, adds up to
  11 points over standard beam at 0.15 times its tokens and matches
  best-of-5 with the same check at a third of its tokens. Repeated
  actions against earlier turns are common for the open model and rare
  for the closed one. For this work: two things the plan treats as open
  are measured here at a much larger scale. A check of the first answer
  with the tools is an answer-verification arm with a known cost (one
  more lookup), the opposite of the single final read the agent has
  now; and repeats against earlier turns are the "lookups that restate
  the question" of the plan item, which a weaker model makes more of. No
  multi-hop Wikipedia set and no 7B model, so neither number transfers;
  cite in the cost paragraph and in the related work on verification.

## 2026-12-18

New and cross listings read (cs.IR, cs.CL and cs.AI, 419 distinct ids
without replacements, none already logged); every title screened, 24
abstracts read, three bodies (two HTML, one PDF). Value-aware memory
selection (2612.29081, the HotpotQA "memory unit" is an evidence passage,
100 questions, no-memory scores 0.000 F1 and is not explained), RAG
components under a factorial design (2612.27580, no multi-hop set),
query-aware truncation (2612.27807, long-context, not retrieval) and a
source-inconsistency check for web agents (2612.28658) read and left out
with 16 others.

- 2026, What Do Additional Agents Buy? A Controlled Comparison of
  Single- & Multi-Agent Systems (arXiv 2612.28759). Each multi-agent
  system is set against its own program run as sequential turns in one
  context (same prompts, tools and model-call budget at 1x, 2x, 4x),
  paired on the same tasks, Holm-corrected. On the newest backbones the
  single context matches or beats every multi-agent design (SWE-bench
  Lite -1.7 and -3.0 points; on BrowseComp-Plus at 4x, multi minus
  single +1.6 on Sonnet 5 and -0.3 on Gemini 3.8 Flash), at 1.2 to 1.6
  times less cost. The exception is weaker backbones on evidence search:
  BrowseComp-Plus at 4x +15.8 [+7.5, +24.2] on Qwen3-235B and +5.4
  [+1.9, +9.0] on Sonnet 4.6. The authors trace it to the single context
  stopping early or plateauing, which fresh subagent contexts undo. For
  this work: the main agent over subagents has so far been set against
  ircot and the single agent, which run a different procedure at fewer
  calls (7.2 against 2.8 for ircot on explore, before any round). None of
  these separates what the decomposition buys from what separate
  contexts buy. Their control would: the same plan, its lookups run in
  turn in one context with one growing notebook, at the same calls. A 7B
  model is on the weak side of their split, so their result predicts
  that separate contexts help here. Cite beside 2612.04274 and 2611.17610
  in the cost paragraph; the one-context run of the plan belongs on the
  open list beside ircot at matched calls.

- 2026, Closed-Book Thinking: Cutting the Decoding Cost of Long-Context
  Reasoning with Notes (arXiv 2612.28085). One tool call writes notes
  from the document, after which the document is hidden for the rest of
  decoding. Long-context QA (RULER, QMSum, LongBench v2, LooGLE,
  ZeroSCROLLS), Qwen3.6-27B and Gemma-4-31B, a 4B judge, paired bootstrap
  over questions. Zero-shot with thinking, Qwen loses 3.8 points (83.5
  against 87.3); after SFT and RL with a read-cost penalty it is level
  (87.7) at 0.17 times the modeled decode time. The notes keep 61% of
  evidence words on single-span questions and 35% on multi-span ones,
  and against vanilla given the same training the cost is in multi-span
  sources only (-3.3 [-5.6, -0.9], n=551; single-span -0.2). For this
  work: the agent's keep step and notebook read are this protocol in
  retrieval form (the final read never sees the full retrieved text),
  and their loss sits where the agent's dropped losses sit, evidence
  spread over several places. Their gap closed with training against a
  read penalty, not with prompting, which bears on how far a prompt
  change to the keep step should be expected to move dropped. Cite in
  the paragraph on what the final read is given, beside 2612.25581.

## 2026-12-17

New and cross listings read (cs.IR, cs.CL and cs.AI, 301 distinct ids
without replacements, none already logged); every title screened, 24
abstracts read, four bodies (HTML). A preference signal from answers with
and without retrieval (2612.25176, F1 up and judged correctness not,
+0.60 pp [-0.79, +2.04]: the EM gain is form), ViOMuRe (2612.27085,
citation gaps in Vietnamese multi-document QA, conjunctive and not bridge
items), a served-against-written memory priority study (2612.25252) and
16 others (domain systems, training methods, serving) read and left out.

- 2026, Sentence Filtering for Adaptive Retrieval-Augmented Generation in
  Multi-Hop Question Answering (arXiv 2612.25581). Two untuned sentence
  filters inside SeaKR (LLaMA-2-Chat-7B, BM25 over Wikipedia, 3 passages a
  step, at most 5 steps): within each passage keep sentences with cosine
  at least 0.3 to the question, or keep the top 5 over all passages. On
  the full HotpotQA and 2Wiki dev sets neither differs from SeaKR
  (HotpotQA EM 0.290 and 0.278 against 0.285; 2Wiki 0.284 and 0.278
  against 0.280; paired t-tests, Bonferroni), and the per-passage filter
  beats the pooled one. The filtered text is not carried to later steps,
  which the authors say causes repeated queries and early stops, and the
  filtered arms answer from the rationales only while SeaKR picks the
  less uncertain of two answers, so the arms differ in more than the
  filter. By hand on 25 2Wiki questions: right answers from two errors
  cancelling, and a model sure of a wrong bridge that never searched. For
  this work: the closest published counterpart of the agent's keep step
  (a reader-side selection of sentences in a 7B multi-hop loop), and a
  null. It is the other side of what Stage 6b found: the notebook reads
  better than ircot's full context where the string is there (0.618
  against 0.500) and pays in the dropped. A similarity filter keeps
  nearly everything (99 of 110 checked sentences) and so drops little and
  gains little. Their confound (the selection not carried to the next
  step) is what the agent's notebook avoids by construction. Cite beside
  B1 to B9 as a null for untuned pruning, with its arm confound named;
  their right-by-cancellation cases are the illusion cell seen from the
  other study.

- 2026, TRIDENT: Post-Selection Evidence Accountability for Token-Efficient
  RAG (arXiv 2612.25259). Checking whether a shortlisted passage supports
  a claim is post-selection inference: a verifier calibrated on random
  passage-claim pairs accepts too many unsupported shortlisted pairs (at
  nominal 0.05 it rejects 0.157, 0.087 and 0.180 of the null pairs on
  HotpotQA, 2Wiki and MuSiQue as wrongly supported, 1.7 to 3.6 times
  nominal; 0.047, 0.035, 0.045 when calibrated on shortlisted pairs).
  Certified support is rare (at least one certificate on 2.7% to 16.8% of
  queries, complete cover on at most 0.6%). A facet-covering selector
  under 500 tokens reaches mean F1 41.7 at 408 evidence tokens against
  RECOMP's 41.0 at 488 (RECOMP ahead on two of three sets), and dropping
  facet cover costs 13 to 17 F1; raw NLI scores come within 1.7 F1 of the
  calibrated ones. For this work: two things. A support check run on what
  a retriever already ranked high is optimistic unless calibrated on that
  ranking, which bears on any reading of "the reader judged this
  sufficient" in the stop audit; and the certified-answer EM gain (+16.6
  on 2Wiki) is observational, the same caveat the 2x2 carries for
  complete evidence. Cite in the evidence sufficiency paragraph, not as
  a method to adopt: the facet cover needs a decomposition and the gain
  over RECOMP is within what one set flips.

- 2026, EnterpriseSaga: A Billion-Token Benchmark for Evidence Retrieval
  and Reasoning over Evolving Enterprise Knowledge (arXiv 2612.25235). 966
  questions (802 multi-hop) over 809,170 synthetic company files. Agents
  lead pipelines on multi-hop questions (an end-to-end agent 45.1 against
  hybrid with a reranker 35.3) and trail them on synthesis (29.6 against
  44.0); with the gold files given the score is 96.2. Multi-hop questions
  where a value found at one step selects the next step's evidence score
  32.3 against 48.1 for the others (descriptive). Growing the background
  from 50k files to the full corpus with the gold fixed takes the agent
  from 82.0 to 55.0 and Recall@20 from 78% to 57%. Cost: 94,558 tokens a
  question against 29,825 for the pipeline, for +6.3 points; a shell
  agent spends 1.3M tokens for 2.2 more. For this work: N3's question
  (does planning pay more when search is hard) answered in one direction
  on a far larger corpus, with no paired test and an LLM judge, and the
  same pattern as N1 by question family: the agent's gain is in chains,
  not where everything is read at once. The dependent-step gap is the
  pasted-wrong count of 15 and 16 Dec on musique at scale. Cite beside N3
  and the cost columns (7.8 calls against 8.6, preregistration 4); its
  numbers are not comparable to the pools here.

## 2026-12-16

New and cross listings read (cs.IR, cs.CL and cs.AI, 378 distinct ids
without replacements, none already logged); every title screened, 19
abstracts read, one body in part (HTML). More Agents, More Echo
(2612.24280, shared facts outweigh one agent's private fact in
orchestrator-worker systems; the agent here passes kept sentences, not
messages, so the mechanism does not carry), the Evidence-Bottleneck Agent
(2612.23655, restricting what the deciding model reads beats telling it
what to ignore, psychiatric text; the same point B1 to B9 already rest on),
SAADI (2612.23014, index-time document state for long documents),
CertMem (2612.24625, conversational memory), SkillRefiner (2612.22969,
no QA), DocsQA (2612.23599), a form-bias survey (2612.24877) and a
judge-correction note (2612.25066, nothing here is judged by a model)
read and left out.

- 2026, T²-Cache: Selective Procedural Memory Intervention for Search
  Agents (arXiv 2612.24730). Procedure cards written from verified
  trajectories are inserted into a frozen Search-R1 agent's prompt, at
  most one per question, by a two-head selector (expected gain, risk of
  harm) trained on 90,000 matched with-card and without-card rollouts;
  the selector abstains on about half the questions. Four-set multi-hop
  macro EM goes from 25.1 to 32.0 (3B) and 32.5 to 38.1 (7B), and
  as the card bank grows, always-on and similarity-retrieved cards lose
  accuracy while the selector holds. For this work: the closest published
  counterpart of the memory study, and its gain is entirely in deciding
  where a card goes, learned from paired rollouts at a scale the memory
  study never had. That matches what A7 found at small scale: where a
  lesson is shown mattered a little (region above flat, +0.030
  uncorrected), what it says did not (shuffled level with region), and
  nothing beat no memory. Cite beside the five closed gates as the
  positive case and its cost, not as a contradiction: a learned selector
  over paired outcomes is a different method from lessons with a utility
  count, and Search-R1 was trained to search, the 7B here was not.

- 2026, In-Context Skill Libraries (ICSL): A Framework Study for
  Training-Free Skill Learning from Raw Experiences (arXiv 2612.23799).
  Prose skills extracted from an agent's own successful and failed
  rollouts, placed in the actor's prompt with no weight update, raise
  task success on TextCraft (+0.104) and ALFWorld (+0.260); on HotPotQA
  the best library scores 0.825 answer F1 against 0.828 without skills.
  For this work: an independent null for training-free experience memory
  on the same dataset, from a different method (whole skill libraries,
  not regional lessons) and a stronger setting. Together with the A5 and
  A7 tables it says the gain such memories show on embodied tasks does
  not appear on multi-hop QA over a fixed pool. Cite in the negative
  results section; the abstract gives no interval, so the claim is level,
  not shown equal.

- 2026, Faithful but Wrong: Romanized Code-Mixed Queries Break Retrieval
  While Faithfulness Metrics Barely Move (arXiv 2612.23682). 421 queries
  in romanized Tamil, Telugu and Hindi: retrieval falls (nDCG@10 -0.143
  against English queries) and answer correctness by 21.6 points, while
  lexical groundedness is unchanged and two entailment faithfulness
  scores fall 4.2 and 6.6 points. Among answers produced, correctness is
  68.5% when the answer is in the retrieved context and 2.3% when it is
  not. For this work: the illusion study's 2x2 in another setting, with
  the opposite corner. On a single-hop, open-domain pool the correct
  answer almost never arrives without its evidence; that is the
  comparison that makes the multi-hop distractor setting's cell worth
  measuring, and a second reason the paper reports evidence and answer
  apart instead of a faithfulness score.

## 2026-12-15

New and cross listings read (cs.IR, cs.CL and cs.AI, 604 distinct ids
without replacements, none already logged); every title screened, 16
abstracts read, two bodies in part (HTML). DISC (2612.20834, a retrieval
policy and a sufficiency policy trained apart with RL on four multi-hop
sets; nothing for a frozen 7B with fixed prompts beyond the point,
already made under N3, that a sound decomposition can still be a poor
set of queries), relation evidence retrieval over Wikipedia (2612.19826,
a benchmark only), explicit verifier verdicts in revise loops
(2612.19424, maths and detoxification), an evidence-retention benchmark
for context compression (2612.22551, not QA over pools) and ExperienceCompiler
(2612.22033, tool libraries from verified traces in stateful
environments) read and left out.

- 2026, When Does Structure Earn Its Cost? Graph Paths, Model-Guided Flat
  Search and the Judge in Multi-Hop Fact-Checking (arXiv 2612.21944).
  Eight passages are chosen from the same forty candidates either by
  ranking each against the claim or by reserving slots for the passages a
  chain or follow-up led to. On generated worlds the reranked hybrid arm
  puts the whole chain in the packet for 14.6% of multi-hop claims;
  reserving an extracted graph's path from the same candidates gains 74.0
  points (71 claims improved, none worsened, n=96), and on 400 HoVer
  claims reservation lifts model-guided flat search from 40.2% to 72.2%
  with MiniLM as the final ranker (a gain of 16.5 with BGE).
  On the same stored HoVer packets the accuracy gain of guided search over
  hybrid retrieval is 2.2 points with a 9B judge and 13.0 with a reasoning
  27B judge (paired change 10.8 [5.8, 16.0]). For this work: the
  eviction of a bridge by a selection made against the question alone is
  what the illusion study's dropped cell and the agent's keep steps both
  are, measured here with the pool held fixed, which is the control the
  dropped counts lack. The agent already reserves in their sense (each
  lookup keeps its own sentences), and its remaining dropped answers come
  from a subagent's keep step, not a reranker. The judge result is a
  second reason to write "one 7B reader" into every claim: how much more
  complete evidence buys depended on the reader by a factor of six there.

- 2026, Near-Miss Context Contamination and Language-Asymmetric Evidence
  Arbitration in LLMs (arXiv 2612.19806). Single-hop QA (Mintaka,
  PopQA): adding a true, relation-matched fact about a nearby entity, no
  contradiction, raises adoption of that entity's object over the
  no-context rate, on every model and language tested (2.3 to 6.0 points
  on English Mintaka, up to 64.8 on English PopQA for the weakest model),
  less than a direct contradiction does. For this work: a controlled
  measure of the reply class the 14 Dec musique count found by hand,
  another entry of the same list or a neighbouring entity read from the
  answer's own paragraph, and of what HotpotQA's distractors are built to
  be. It is single-hop and closed-domain, so it says nothing about where
  in a chain it happens; cite beside the decomposition's wrong-bridge
  share, not as evidence for it.

## 2026-12-14

New and cross listings read (cs.IR, cs.CL and cs.AI, 341 distinct ids
without replacements, none already logged); every title screened, 22
abstracts read, one body in part (from the PDF; no HTML). Premature
completion claims in tool chains steered through a residual direction
(2612.17897; tool calling, not QA, and the fix is an activation
intervention), a token-level evidential-support probe that cannot tell
a wrong value read from present evidence from a right one (2612.18702,
10-K filings), a recursive dense retriever trained for multi-hop chains
(2612.18472, open corpora, MuSiQue Recall@5 only), outcome-level
uncertainty for multi-step agents (2612.17799), evidence displacement
when a listwise reranker's pool grows (2612.18476) and evidence handoff
between EHR agents (2612.17996) read and left out.

- 2026, ADMIT: Support-Gated Memory-Write Admission for Document QA
  Agents (arXiv 2612.18217). Before an agent stores an intermediate
  answer for later steps, it checks that the value occurs as a substring
  of the text the reader was given; on failure it rereads once, and if
  that also fails the value is kept out of memory while the answer stays
  visible as unverified. Frozen Qwen3-VL-8B reader, text only. Its
  appendix B.13 runs a sub-question agent close to the one here: a
  planner writes one sub-question at a time from the stored (sub-question,
  value) records, BM25 returns six paragraphs, the reader answers, at most
  four hops or until the planner says the records answer the question,
  then a final read over the records plus six paragraphs for the main
  question. 2Wiki and MuSiQue over the paragraphs of a 1,000-question
  sample (a shared pool, not each question's own), arms and analysis
  script recorded before the run on unused questions, paired bootstrap.
  Gating the sub-answers changes final substring EM by -0.13 [-0.67,
  0.27] on 2Wiki and -0.13 [-0.80, 0.40] on MuSiQue; on a second
  registered run of 1,000 questions each with an improved agent it is
  0.00 on 2Wiki and -0.60 [-1.10, -0.20] on MuSiQue. A planted-distractor
  audit (on their document set, M3DocVQA) says why it cannot help with
  wrong bridges: the gate admitted 111 of 114 answers that copied the
  planted distractor, because a wrong entity read from the text is in
  the text. Their default check on the
  final answer (it must occur in the final read's own six paragraphs)
  fails 25.9-50.2% of synthesized answers, since those are composed from
  earlier records, and the reread replaced 29-74 correct answers per
  setting, of which 4-11 came back correct; letting the check also see the stored
  values raised ADMIT's final EM by 5.25 points [4.48, 6.07], averaged
  over the four confirmation settings. For this work: the
  obvious guard against the wrong entity pasted into a #k lookup (8 of
  the 32 dropped answers on explore), "only paste a lookup answer that
  appears in the sentences it was read from", has been tried on a
  sub-question agent over 2Wiki and MuSiQue with an 8B reader and does
  nothing for accuracy; in the distractor setting a wrong bridge here
  is normally a string from the pool, so it would pass. A check on a
  lookup answer has to test the relation (their annotators found 18% of
  rejected initial writes relation-supported, and model verifiers add
  3.24-5.98 calls per question), not presence. Their final-answer check is
  also a warning for any grounding check on the final read: required
  against the main question's paragraphs alone, it rejects answers the
  notebooks support and the repair loses most of them. Cite with
  SupportChain and B1/B5 as the tested null for string gating of hop
  answers.

## 2026-12-11

New and cross listings read (cs.IR, cs.CL and cs.AI, 331 distinct ids
without replacements, none already logged); every title screened, 16
abstracts read, four bodies in part. Query-aware handoff summaries that
lose evidence later questions need (2612.16320; QASPER, not multi-hop,
and the loss vanishes where the later question's evidence overlaps the
current one's, the bridge case here), MAGNET (2612.16618, a hop-to-hop
reranker against IRCoT on 2Wiki and MuSiQue, results in figures only),
temporal slot obligations with complete traces behind 167 rejected
answers (2612.15511, earnings calls), paired counterfactual tests of
harness edits from a shared state (2612.17171) and experience read as
cases or rules (2612.16090) read and left out.

- 2026, HopAlign: Test-Time Alignment of Intermediate Executions with
  Question Structure for Multi-Hop Question Answering (arXiv 2612.16573).
  Names an "execution gap": a hop that answers its own query correctly
  from retrieved evidence yet does not advance the original question. A
  parse of the question (SPRING AMR) gives slots; at each hop the next
  unresolved slot becomes the active requirement, four sampled executions
  are ranked by a reward model trained on GPT-4.1 rollouts from HotpotQA
  and 2Wiki train, the best and worst are contrasted to write feedback,
  and the hop is revised up to twice; inference runs until the answer
  slot is resolved. Full dev splits in the distractor setting (retrieval
  over each example's own passages, bge-base, top five), mean of three
  runs, paired bootstrap against the strongest rerun baseline. With
  Qwen3-8B: HotpotQA EM 51.2 against 49.8 for REAP and 41.9 for ReAct;
  MuSiQue EM 31.5 against 28.1. On 5,643 non-final MuSiQue executions,
  judged against the gold decomposition (judge F1 about 0.89-0.91 on 200
  hand-labelled cases), 53.0% of locally valid executions fail the gold
  requirement for REAP and 39.8% for HopAlign (paired difference 13.2
  points, [10.6, 15.9]). No IRCoT row and no open-corpus setting. For
  this work: the execution gap is a published name, with a judged rate,
  for two of the losses that remain here, plans whose lookups each
  succeed but never ask the last hop, and a correct-looking answer of the
  wrong entity pasted down the chain. Its stopping rule (keep going until
  the question's answer slot is filled, not until the plan runs out) is
  the check the one-lookup bridge plans lack, and it already exists in
  print; any planner change aimed at those plans should cite it and
  report the same quantity, the share of lookups that answer their own
  query but not the slot the question needs, from the committed traces.

- 2026, Sampling or Coordination? Cost-Accuracy Frontiers for Homogeneous
  Small-Model LLM Agent Workflows (arXiv 2612.15580). Qwen2.5-3B-Instruct,
  4-bit and local, on GSM8K, MATH, MMLU, MMLU-Pro engineering and
  HumanEval: at equal or lower total tokens no debate, generator-evaluator
  or planner-executor workflow was detectably more accurate than the best
  self-consistency or single-call configuration on any task; on GSM8K (500
  items) the planner-executor is beaten by the single call by 5.1 points
  at 1,520 fewer tokens per query. Their cost-matched dominance test takes
  every cheaper sampling configuration and calls a workflow dominated if
  one of their accuracy-advantage intervals lies above zero. They also
  find identical configurations moving between runs by more than their
  within-run intervals, so a comparison whose arms come from two runs
  needs a same-run check. Not retrieval and not multi-hop. For this work:
  the confirmed +0.022 EM over ircot is set against ircot at its own cost,
  not against ircot given the agent's 2.7 times the calls. 2612.04274
  (below) already asked for the frontier plot; this one names the baseline
  that would sit on it at the agent's cost, and at 3B no workflow beat
  it. The cheap version of their test here is ircot with a majority vote
  over about three samples (or a deeper retrieval budget) at matched
  calls, run on the same 2000 held-out questions in the same run; until
  then the write-up should say the agent's gain is not shown to beat
  spending the same calls on the baseline.

## 2026-12-10

New and cross listings read (cs.IR, cs.CL and cs.AI, 330 distinct ids
without replacements, none already logged); every title screened, 12
abstracts read, three bodies in part. Evidence spread as a dense-retrieval
difficulty axis (2612.14861), citation claim verification with agentic RAG
(2612.14537), multi-turn GraphRAG with an evidence memory (2612.14996), a
pre-prefill evidence selector (2612.14279), a harness-evolution system for
deep research (2612.15230), a deconfounded memory for ML-engineering agents
(2612.14007) and long-term agent memory as evidence access (2612.13756) read
and left out.

- 2026, ROPE: Relational Orchestration of Parallel Evidence for Multi-Hop
  RAG (arXiv 2612.15038). One call compiles the question into relation
  queries with dependencies, an unknown intermediate answer left as a
  placeholder, and retrieves sentences for all of them in parallel; the
  bindings are resolved afterwards, when sentences are assembled into
  evidence groups. Their stated reason is the serial chain's failure, "an
  early error can redirect all later retrieval". 1000 questions each of
  HotpotQA, 2Wiki and MuSiQue (the HippoRAG2 sample), Qwen3-Embedding-0.6B,
  GPT-4o-mini as reader: HotpotQA containment 70.9 against 69.7 for IRCoT;
  complete-chain title recall at 300 tokens 81.4 against 75.5. Paired
  bootstrap on the ablations, none on the main table. For this work: a
  published plan shape the agent here does not have. The main agent's
  chains paste the first lookup's answer into the next lookup, and the
  trace counts put a wrong entity pasted on behind 8 of the 32 dropped
  answers on explore and 4 of the 20 read by hand held out (24 Nov, 7
  Dec); a placeholder plan searches the second hop's relation without
  that entity. Against that, the held-out gap of 5 Dec is
  one-lookup plans that never ask the second hop at all, which ROPE's
  compiler would have to write; cite it beside any planner change as the
  design that already avoids pasting, not as evidence that it would help a
  7B planner.

- 2026, ParetoPush: Expanding the Accuracy-Efficiency Frontier of Search
  Agents Beyond Their Natural Rollouts (arXiv 2612.14034). Forces the
  agent to answer after every tool call on its own rollouts and tracks its
  confidence in the gold: on over 60% of trajectories it peaks at an
  intermediate stop and then falls, 21-29% of natural stops are dominated
  by an earlier stop at least as confident and cheaper, and stopping at
  the best point in hindsight would add 4-14 EM for 23-29% fewer calls.
  It then trains Qwen2.5-7B to stop there (SFT, GRPO and a token-level
  distillation). 200 questions per benchmark, an LLM judge, no intervals or
  seeds; the main table did not render in the HTML, so no per-benchmark
  numbers here. For this work: the prefix audit is the stop audit's
  question asked of an agent, and its decline after the peak is the
  opposite sign to round 1 here, where cutting each lookup to one search
  cost 0.048 EM (B3). The answer at every prefix is not in the committed
  traces (only each lookup's final answer is), so the comparison needs a
  Mac run with forced answers; cite it with the stop audit.

- 2026, ProofKV: Compiling Complete Evidence Chains into Reusable KV
  Memory for Structured-Evidence QA (arXiv 2612.14415). Keeps whole
  evidence chains under a token budget instead of scoring spans one at a
  time: at 512 tokens 46.0% of held-out MuSiQue questions keep a complete
  gold chain against 27.0% for the same scorer ranking spans
  independently; removing one link at equal bytes costs 10.6 to 15.6 F1
  (HotpotQA paragraphs 69.3 to 53.7). Same-question, same-budget controls,
  paired bootstrap and sign-flip tests with Holm, design settled on
  held-out gates; an appendix places the first stage where the gold chain
  is lost. For this work: the cleanest published "one missing link breaks
  the chain" with matched bytes, and a loss-localisation table in the
  spirit of `agent_losses`. The agent's keep steps score sentences per
  lookup, which is their independent-ranking baseline in kind; the
  one-sentence notebooks at EM 0.148 on explore (counted before round 4)
  are the same
  observation without a matched-budget control.

- 2026, Improving the Improver: Does Recursive Harness Improvement Emerge
  in Web Search Agents? (arXiv 2612.14010). A creator model edits a search
  agent's harness generation after generation, each generation's creator
  measured under identical conditions: evolved creators can beat the first
  one, but the gains fluctuate across generations rather than accumulate,
  which a first-against-last comparison hides. Abstract only. For this
  work: Stage 6b is the same loop done by hand (one change, a matched
  control, kept on the exploration folds) and reports round 1 to round 4
  as one paired number (+0.036 on explore, 22 won / 4 lost). Each round
  is also paired against its own control there, so the per-round record
  exists; the write-up should show it round by round, with the rounds
  where nothing was kept, rather than only first against last.

## 2026-12-09

New and cross listings read (cs.IR, cs.CL and cs.AI, 584 distinct ids
with replacements, none already logged); every title screened, 15
abstracts read, one body in part. Quote-gated verification on PubMedQA
(2612.12552), chain-of-thought error cascades in maths (2612.11852), a
regression-gated skill library for web agents (2612.13341) and failure
attribution on WebArena and AppWorld (2612.12383) read and left out.

- 2026, Not Every Workflow Helps: Discover, Verify, and Assemble
  Workflows for Agentic RAG (arXiv 2612.11788). Reuses workflows
  extracted from an agent's own past runs, and names three ways that
  reuse hurts: a workflow's gain changes sign across evidence states
  (Workflow Reversal; in their operation-level audit retrieval is +0.186
  on hop-deficient questions and -0.147 on noise-dominated ones), the
  agent re-enters the same noisy region (Noise Amplification Loop), and a
  workflow's trajectory success barely tracks its paired gain over doing
  nothing (Success Mismatch; Spearman 0.02, [-0.34, 0.59], while success
  tracks how easy the region already is, 0.67). REMEDY-RAG admits a
  workflow only after its gain over no intervention, conditioned on the
  starting evidence state, has been verified, and otherwise does nothing.
  Frozen Qwen3-8B executor, 1000 questions each of NQ, TriviaQA,
  HotpotQA, 2Wiki and MuSiQue: 50.8 macro F1, +1.56 [0.73, 2.41] over
  the strongest baseline, paired bootstrap over three seeds with Holm.
  For this work: the closest published counterpart to the memory study's
  five closed gates, and a reading of why they closed. The memories here
  stored past retrieval outcomes and reused them by outcome; their
  Success Mismatch says outcome is not the reused behaviour's paired
  contribution and favours questions that were easy anyway, which is the
  shuffled-copy and repeat-the-old-arm controls' result put as a
  mechanism. Their admission rule, a verified paired gain over a
  no-intervention control per evidence state, is what this repo applied
  only afterwards, as the gates; it should be cited beside the negative
  result as the design that already does it. For Stage 6b, Workflow
  Reversal is a warning about averages: a change could help the dropped
  answers and hurt the read ones and net to nothing, so each round's
  paired effect belongs beside its moves by loss place (round 4's
  `_moves.csv` already does this; rounds 1 to 3 report wins by place in
  prose only).

- 2026, What Do Extra LLM Calls Buy? A Break-Even Analysis of Voting,
  Discussion, and Cascades in Financial Numerical QA (arXiv 2612.13402).
  Prices extra API calls and the errors left over in dollars, five LLMs
  on 1,047 FinQA and 695 TAT-QA questions: extra calls mostly break ties,
  discussion mends a wrong majority on at most 1.6% of questions, the
  cascades frozen on development fail non-inferiority, and some
  break-even gains sit below the minimum detectable effect. Abstract
  only. For this work: not multi-hop, so a citation for method. The
  agent's confirmed +0.022 EM over ircot comes at 2.7 times the calls; the
  write-up should give that gain with the smallest effect 2000 paired
  questions resolve at the observed discordance and a per-call figure
  (0.022 over 4.9 more calls, about 0.0045 EM per extra call), not only its p value, so
  a reader can price it.

## 2026-12-08

New and cross listings read (cs.IR, cs.CL and cs.AI, 1159 distinct ids
with replacements, none already logged but 2612.02064); every title
screened by keyword and by eye, 8 abstracts read, two bodies in part.
Marginal-Utility Gating (2612.09200, admit a passage only when it moves
the answer, medical QA, no multi-hop), DIVA (2610.32181, stop asking when
no check can change the decision, not QA), sibling action values for
search agents (2612.09357, trained 3B/7B policies) and CHASE (2612.09862,
conformal pruning over knowledge-graph walks) read and left out.

- 2026, When Evidence Metrics Disagree? Controlled Evaluation of Budgeted
  Multi-Hop Question Answering (arXiv 2612.09880). A protocol (CEAP) that
  ties every evidence annotation to its source occurrence, counts the
  tokens actually shown to the reader, and varies one pipeline stage at a
  time. On HotpotQA, with the predictions held fixed, the definition of a
  match moves measured coverage: two retrievers level under whole-unit
  equality (-0.01 points) are 2.01 [0.12, 3.89] apart when a slot counts
  as matched by containment in a selectable passage; over the corpus exact
  coverage is 21.35% and exact-or-contained 51.31%. On MuSiQue an expanded
  proposal family's best-case headroom (25.89 against 17.02 F1) falls to
  -0.04 [-0.91, 0.74] against the binary one once candidate counts and
  lengths are matched. Paired question-level bootstrap, Qwen3.5-4B and
  Qwen2.5-7B readers at 192-768 token caps. For this work: two things the
  repo already says as caveats, measured. The "read / dropped / never
  retrieved" placement of `agent_losses` is one match definition (exact
  string per sentence), and its counts would move under containment or a
  passage unit the way theirs do, which is a reason to report the
  placement's definition beside every count and not to compare placements
  across definitions. And the agent reads 3.7 sentences against ircot's
  13.1: comparisons of what each "saw" are not length-matched, so "EM where
  read" (0.618 against 0.500) mixes notebook length with notebook quality.
  A length-matched control (ircot's read cut to the agent's sentence count
  by its own order) is the form their matched alternatives suggest; the A2
  control (the single agent's full context, 0.032 below its notebook) is
  the other direction of the same question.

- 2026, DAGent: Evaluate-then-Grow Planning for Deep Research Agents
  (arXiv 2609.39154, NeurIPS 2026). A DAG multi-agent system whose
  orchestrator grows the task graph one batch at a time, conditioned on
  each finished node's answer, a self-reported confidence and a list of
  uncertainties (Success / Uncertain / Not Found), instead of planning the
  whole graph first and patching it after a failure. Each node, the answer
  node included, gets only its direct dependencies' compact summaries, with
  full transcripts on request. Same architecture, training-free, Qwen3-32B,
  one greedy pass: grow-as-you-go 47.3 / 55.3 / 65.0 against plan-then-patch
  42.0 / 50.5 / 61.0 on BrowseComp-Plus (150), GAIA text (103) and
  xbench-DeepSearch (100), with 18-40% fewer tokens and 21-35% fewer tool
  calls; no test, no paired counts, no multi-hop QA set, and no analysis
  of a wrong node's answer carried downstream. For this work: it is the
  planner question Stage 6b's counts keep landing on, run the other way.
  The agent's plan is written before any lookup runs, and held out the
  one-lookup bridge plans lose on the second hop no lookup asks for (5 Dec:
  70 of 504 never retrieved; 7 Dec: most of the dropped ones by hand). A
  plan grown after the first lookup's answer is the general form of the
  change the plan already names (a lookup for the entity the first answer
  names); their ablation says it can be cheaper, not dearer, than a fixed
  plan, which matters at 2.7x ircot's calls. Their numbers are on deep
  research tasks with a 32B model and unpaired, so they say nothing about
  a 7B planner on hotpot; the change would still need its own matched
  control and fresh questions.

- 2026, WikiSetRisk: Bounded Graph-Conditioned Evidence-Set Retrieval for
  LLM-Compiled Wikis (arXiv 2612.09466, AAAI-27). Before reading, choose a
  jointly sufficient page set from a directory, then allow at most one
  graph-aware proposal, accepted only when it is valid and has more
  induced-edge support. On 350 frozen MuSiQue items, Page Complete@5 +4.57
  [2.00, 7.43] over the primary policy, and +4.29 [2.00, 6.86] from the
  graph input against a matched-call no-link self-refinement; 32% fewer
  tokens than always refining. For this work: the matched-call no-link
  control is the one the Stage 6-7 evidence-graph item already asks for
  (the query-free degree control), here given as one bounded action
  rather than a strategy a memory chooses. Retrieval-only (set
  completeness), no QA accuracy.

## 2026-12-07

New and cross listings read (cs.IR, cs.CL and cs.AI, 277 distinct ids,
replacements not read; none already logged); every title screened, 16
abstracts read, one body. Reasoning on Demand (2612.06883, upfront plans
against ReAct in an advertising assistant, where static plans fail by
carrying on past what the retrieved context supports) and S-Code
Experiences (2612.07455, a positive, Holm-corrected experience-memory
result for coding agents, not QA) read and left out; the second may be
worth a line beside the five closed gates.

- 2026, Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures
  with Grounded-Bridge Reranking (arXiv 2612.06892). Selection from a
  top-50 pool into the reader's top 5 is where the later-hop gold is lost:
  on MuSiQue the first-hop gold is in the top 5 83.5% of the time (median
  rank 1), the last-hop gold 60.9% (median rank 4), because that passage is
  relevant to the bridge entity and not to the question's words. A causal
  probe (MuSiQue, n=768): appending the annotated bridge entity to the
  query lifts last-hop gold in the top 5 from 54.2% to 74.6%, and a
  control entity matched on length, type and frequency gives 51.3% (2wiki,
  n=247: 43.7% to 98.8%). The method is one zero-shot call that writes a
  short chain naming the bridge, then an entity index that promotes at
  most one rare-entity passage; the ablation puts the gain in naming the
  bridge (+3.1 to +3.5 recall@5), the grounding step adds 0.3. Open-corpus
  splits of about 6k-12k passages, not per-question distractor pools;
  Qwen2.5-14B as reranker and reader, with a 7B check (best in 9 of 9
  cells); paired bootstrap intervals and sign tests. Even with every gold
  passage in the top 5 the 14B reader reaches only 64-72 F1, the 7B 14-20
  lower. IRCoT appears as one appendix line (an IRCoT-style loop lowers
  recall@5 by 0.7), not as a paired QA baseline. For this work: it is the
  same failure as the agent's one-lookup bridge plans held out (5 Dec: 70
  of 504 never retrieved, and no lookup named the answer's paragraph in 55
  of 64), seen at the reranker instead of the planner: the second hop's
  paragraph is not found because the bridge is never stated. Its probe is
  the design the plan says its counts lack: inject the bridge (here, a
  lookup naming the entity the first answer gives) against a matched
  control entity, on the same questions, so the gap is not left to the
  model's choice of plan shape. It does not test a planner, a keep step or
  a stop, and on distractor pools the candidate set is ten paragraphs, so
  the size of its selection loss does not carry over. Cite in the agent
  write-up for the query-invisible bridge and the matched-entity control,
  and in the measurement study beside the reader gap with all gold present.

## 2026-12-04

New and cross listings read (cs.IR, cs.CL and cs.AI, 367 distinct ids,
replacements not read; none already logged); every title screened, 18
abstracts read, three bodies. MESH (2612.05915, a checklist agent that
searches until every missing item is supported, on a pool built from the
first 500 hotpot dev distractor sets with a frontier model; the checklist
and its stop rule are never ablated, and its EM 0.64 against 0.62 for
LLM-Wiki is unpaired with no intervals) and EDGAR (2612.05065, rollback
after early errors with a trained controller, on WebShop, ALFWorld, GAIA
and FRAMES) read and left out.

- 2026, Learning to Learn Experiential Knowledge (arXiv 2612.06319). A
  notebook model rewrites a persistent free-text notebook after each task,
  and a separate, frozen task model reads it, so the writer can be changed
  with the reader fixed. Streams of 40 tasks from AppWorld, ALFWorld and
  MiniGrid, each from an empty notebook, Qwen3.5-9B as the task model. On
  AppWorld held out (Test-Normal / Test-Challenge) the task model scores
  1.0 / 0.2 with no notebook, 3.2 / 0.0 when the base 9B writes it, and
  36.5 / 23.0 when a frontier model writes it; the 9B writer after SFT and
  then RL (each update credited with the later tasks it can influence)
  reaches 34.0 / 25.8, and average held-out success goes from 33.6 to
  53.8. AWM, ReasoningBank and ACE on the untrained 9B stay near zero on
  AppWorld; on ALFWorld the untrained harnesses do help (50.7 without
  memory, 62.8 to 68.8 with one). Means over the first 10 streams per
  split, no intervals; the credit ablation on two seeds. For this work: in
  all five closed gates the same 7B model wrote the memory and read it,
  so a null there cannot tell a store written badly from one written well
  and not used. Swapping only the writer separates the two, and on AppWorld
  nearly all of the failure is in the writing. The gates' write-up should
  say which role each gate tested and not read the nulls as "memory does
  not help a 7B reader". If a memory question is ever reopened, the first
  control is notes written by a stronger model and read by the same 7B, as
  a ceiling and not a deployable arm. Nothing in Stage 6b changes. What it
  does not show: QA, retrieval, or distractor evidence; its tasks give
  feedback on every task within one environment, and its gain comes from
  training the writer, which is outside a one-model, no-training setup.
  Cite in the memory gates' write-up beside 2611.26361 and 2611.11342, as
  the writer-swap evidence that a small model's own memory fails at the
  writing step.

## 2026-12-03

New and cross listings read (cs.IR, cs.CL and cs.AI, 305 distinct ids,
replacements not read; none already logged); every title screened, 10
abstracts read, two bodies. LEAN (2612.03679, a separate compressor over
an open Wikipedia corpus) and E2SG (2612.02997, experience guidance built
and scored on the same math problems) read and left out.

- 2026, What Survives Preregistered Testing in Multi-Agent Handoffs?
  (arXiv 2612.04274). An orchestrator splits a request with conditional
  requirements across parallel subagents and a merger joins their parts,
  scored exactly with no judge. Crossed: subagents see the whole request
  or a brief, hand back summaries or structured records, and the merger
  rereads the request or not. Seven preregistered layers, over 8,000
  workflows, nine models. Rereading at merge helped Qwen3-8B on the
  original tasks (+5.6 points, Holm p 0.028) and not on fresh ones (+2.4,
  p 0.44); visibility and handoff-form effects varied across the three
  task sets (I^2 86% and 87%). A single agent reading the whole request
  was the cheapest design for every model, under a fifth of any parallel
  design's cost with GPT-6.1. For this work: their single context is the
  single agent here, and the confirmation states the main agent's +0.022
  over ircot at 2.7 times the calls and leaves equal compute out. Their
  quality and cost frontier (an arm is dominated when another is both
  better and cheaper) is the form that sentence should take: ircot, the
  single agent and the main agent on one plot of EM against calls per
  question. The merger reread is what B1 and B5 varied here (what the
  final read is given), and their gain chosen on the original tasks and
  gone on fresh ones is the same caution as P1 being mostly the first
  thousand. What it does not show: retrieval, QA, or lookups whose answers
  fill later ones; their fan-out is parallel, so error carried down a
  chain of sub-questions is outside it. Cite in the confirmation's cost
  statement, as the case that a decomposing agent has to beat a single
  context on quality and cost together.

## 2026-12-02

New and cross listings read (cs.IR, cs.CL and cs.AI, 725 distinct ids,
replacements not read; none already logged); every title screened, 11
abstracts read, one body.

- 2026, Select Sentences, Not Reasoning Chains: Efficient Evidence
  Completion via Selective Feedback Retrieval (arXiv 2612.02064). A second
  search with no generation: a distilled TinyBERT scores the sentences of
  the top 16 first-pass documents, the top 3 are encoded with the question
  and nudge the query vector, and 20 more documents are fetched. On hotpot
  (a 509k-document corpus, not the distractor pools) all supporting
  documents are in the top 70 for 87.3% against 76.4% one-pass, and above
  Search-R1 capped at two rounds (84.6%), at 42 ms a query. The selector is
  trained on probes labelled by whether question plus sentence retrieves a
  missing gold document. No reader and no answer metric; the authors say
  it cannot chain two missing hops. For this work: it is the agent's
  second search done without the model, and "what the second search asks"
  (the never-retrieved item of Stage 6b's Next, 20 Nov) has a cheap
  control in it: one sentence-fed query vector against the lookup's own
  rewritten query, on the same questions. Its completeness is a retrieval
  number at k=70, so it says nothing about whether the found paragraph
  would be kept or read; the dropped and read losses here are exactly that
  gap. Cite beside IRCoT as the model-free form of feedback retrieval.
- 2026, Knowing Where Is Not Enough: Evaluating Multimodal Evidence
  Acquisition in Search Agents (arXiv 2612.02456). 802 tasks on 145 sites,
  each with a start URL and a boundary, so that finding the source is
  held fixed and only acquisition within it is scored; trajectories show
  agents reaching the right resource and not inspecting the view that
  answers. For this work: the same split as agent_losses' "dropped"
  (retrieved by some search and not kept) against "never retrieved", on
  web pages instead of a distractor pool, and the same conclusion that
  selection after discovery is where answers go. Cite for the dropped
  category; it has no matched control for a change.
- 2026, Benchmarking Continual Learning in Orchestration Agents (arXiv
  2612.00604). 128 repeated cross-service requests in eight workflow
  families, with service policies changed partway. Memory over the agent's
  own past requests (in-context and external) closes at most 30% of the
  gap from the memoryless agent to maximum reward; a privileged control
  that is handed the most relevant past success closes more than half;
  after a policy change even that control drops and does not recover. For
  this work: their privileged control is the memory study's best-arm
  ceiling (Stage 1b: hotpot oracle 0.735 against hybrid 0.634, routing
  learned from the arms log reaching 0.632-0.638), and the gap they find
  between the oracle and the agent's own selection is the gap the five
  closed gates did not close. Cite with the negative results as agreement
  on where memory fails: choosing from one's own history, not using a
  record that is handed over.

## 2026-12-01

New and cross listings read (cs.IR 37, cs.CL 220, cs.AI 600 entries,
replacements not read; 740 distinct ids, none already logged); every
title screened, 20 abstracts read, two bodies.

- 2026, Toryx Stratum: Evidence Selection for Local Multi-Document QA
  (arXiv 2611.39207). A selection layer picks up to ten of 35 to 45
  candidate passages (the benchmark's supporting passages and distractors,
  padded with nearest neighbours) for a 30B open reader; the control
  holds reader and questions fixed and changes only the evidence. On 200
  development questions per benchmark, hotpot EM is 75.5 with gold only,
  70.0 with the selection and 64.0 with every candidate (+6.0 [+1.5,
  +11.0], paired bootstrap, exact McNemar), MuSiQue +9.0, 2Wiki +3.0 not
  separable; eight against ten passages is level on hotpot and -5.0 on
  MuSiQue, where a short budget drops a needed link. On 300 held-out
  questions hotpot EM is 69.0 and "grounded EM" (exact answer citing every
  gold passage) 66.0; MuSiQue 55.0 against 43.7, with EM 12.7 on questions
  whose selection missed a gold passage. Development numbers informed the
  configuration, so the control is not held out. For this work: the same
  sign as the A2 control (the single agent's full context 0.032 below its
  notebook) at a larger reader, and grounded EM against EM is Part A's
  cell measured by citation rather than by retrieval: a few points on
  hotpot, eleven on MuSiQue. Cite beside A2 and the cell's size; their
  incomplete-selection EM is the Part A question asked of a selector.
- 2026, Where Self-Evolving Memory Systems Lose Their Gains: Failure
  Modes of the Evolution Loop (arXiv 2611.39847). Four self-evolution
  methods for conversational memory, read at the question level: an
  unchanged system evaluated again changes which questions it fails, and
  at least half of the accepted single-step gains sit inside that no-edit
  flip rate; edits aimed at the stage with most failures raise scores but
  break as many untargeted questions, because the edited prompt or
  component is shared by all queries; repairs do not accumulate over
  rounds. Evaluating each revision twice, telling the agent which
  failures are stable, and accepting by paired repairs against
  regressions add 3-5 held-out points with less run-to-run spread. For
  this work: Stage 6b decodes greedily, and the smoke runs reproduce
  their explore runs on 12 questions, so the no-edit flip rate here
  is near zero and the paper's first failure mode is question sampling
  rather than evaluation noise; the second is what B1 and B5 showed (the
  notes line, shared by every final read, lost about as many as it won,
  23 Nov). Its acceptance by repairs and regressions on paired items is
  the rule the rounds already use; its multi-round result is the reason a
  4 won / 2 lost choice like round 4's needed the held-out run. Cite
  beside the round rule and the confirmation.
- 2026, Verification Beats Voting, If the Verifier Is Stronger: Gold-Free
  Answer Selection Without Re-Solving (arXiv 2611.38395). One verification
  call over sampled solutions (math), accepting only candidates whose
  quoted givens and preconditions check, beats the majority vote by 3-6
  points with a stronger checker; the same prompt with the solver checking
  its own samples loses 2-3 points, and free-form adjudication by the
  stronger checker beats the structured form. For this work: the arm left
  open on 23 Nov (an instruction to check each lookup's answer against
  its sentences) would be the 7B model checking itself, which is the
  losing direction here. Cite with 2611.27139 and 2611.25071 when that
  arm is weighed; it is math with sampled candidates, not a chain of
  lookups.
- 2026, Rethinking Decomposition: A Controlled Pilot Study of Agentic
  Text-to-SQL (arXiv 2611.38183). Holds database, schema, prompts and
  verification fixed and compares direct generation with a manager that
  decomposes into sub-questions (selective and forced routing), over
  several model families on 162 questions: no significant gain from
  decomposition, the direct path highest (90% strict) at fewer calls and
  under half the latency; decomposition's wins are offset by its losses.
  For this work: a null for planner-over-subagents in another task, at a
  pilot's sample size, beside the confirmed +0.022 over ircot on hotpot at
  2.7 times the calls. Cite it with the cost row as the case where the
  decomposition did not pay; it has no retrieval and no multi-hop chain.
- 2026, Rotation Is Not Enough: Precedence Cycles and the Design of Order
  Averaging for LLM Readers and Judges (arXiv 2611.40896). Averaging a
  reader over cyclic rotations of its options leaves order effects that
  depend on circular orientation untouched; reversal-closed designs
  (Williams squares) remove them, with preregistered gains over rotation
  on seven backbones. For this work: the position counts of 16, 17 and 22
  Nov wait on "the same notebook read in another order"; if that control
  is run, a reversal belongs beside any rotation, and one reversed read is
  the cheapest arm that is not blind to precedence. Cite only if the
  control is run.

## 2026-11-30

New and cross listings read (cs.IR 31, cs.CL 188, cs.AI 410 entries,
replacements not read; 541 distinct ids, none already logged); every
title screened, 25 abstracts read, four bodies.

- 2026, A Single Pass Captures the Gain of Document Assessment in
  Retrieval-Augmented Generation (arXiv 2611.37839). Holds questions,
  pools, generator and context budget fixed and compares the first k
  documents in pool order against one relevance judgment (0-5) per
  document by the answering model itself, and against dearer recipes
  (three averaged judgments, extra assessor roles, voting over three
  sampled answers). Five open models, Qwen3-4B to Llama-3.1-70B; paired
  bootstrap and exact McNemar. One pass carries the gain; repetition,
  roles and voting add nothing reliable, and the gain is which documents
  enter, not their order. It shrinks as the budget grows (CONFLICTS, k=3:
  +7.6 for Mistral-7B, +1.3 when all ten fit). Held out on MuSiQue
  (Mistral-7B, n 500, 5 documents kept): answer match 11.6 -> 24.0, +12.4
  [+8.6, +16.4], 84 / 22 discordant; the repeated judgment 25.6, not
  separable from one pass (38 / 30, p 0.40). Answer match is a lenient
  substring test, and no gold-evidence recall is given. For this work: a
  same-model single selection pass is where the selection gain sits, which
  is the agent's keep step, and spending calls on repeating it is not
  supported. Its budget result is the other side of the A2 control and of
  B4 / B9: selection helps when the read is short, and when everything fits
  it can only drop. It does not ask whether right answers arrive without
  the gold evidence, so it leaves Part A's question open. Cite beside the
  keep step and the conditional wide reads.
- 2026, FINDER: Studying and Repairing What Test-Time Learning Changes in
  Deep-Research Agents (arXiv 2611.35455). On BrowseComp-Plus (100
  adaptation questions, 630 held out, fixed corpus and dense retriever),
  two context-level experience methods (ACE, a prompt-based hierarchical
  one) on frozen backbones mostly move failures between families rather
  than remove them (ACE on GPT-OSS: search failures 245 -> 219, grounding
  failures 122 -> 147), with small or negative accuracy changes (Qwen3.5-9B
  40.48 -> 39.37 and 39.68). Their playbook of 11-19 lessons, filed under
  find / verify / decide, learned only from questions whose rollouts were
  mixed by contrasting a failure with the cheapest success, and with
  search lessons checked against the deployed retriever, reaches 45.56
  against 26.35 on Qwen3.6-35B (140 fixed, 19 regressed) and 44.13 against
  40.48 on Qwen3.5-9B. One run per configuration, no tests beyond the
  fixed / regressed counts, gold answers needed to adapt, failure labels
  from one model annotator. For this work: the generic memories agree
  with the five closed gates (lessons that shift errors rather than remove
  them, as the global and flat memories did on the agent). The positive
  case is the nearest one to what Stage 6 tried, and it differs in exactly
  what the gates did not have: lessons only from mixed outcomes, tied to a
  stage and checked against the retriever, on far larger models. Cite it
  beside the gates as the nearest positive result, with those differences,
  not as a contradiction. Its "decide" lessons (bare proper noun, strip
  suffixes) are the answer-form losses the 17 and 22 Nov reads set aside
  as forms EM does not credit.

## 2026-11-26

New and cross listings read (cs.IR 14, cs.CL 116, cs.AI 248 entries,
replacements not read; 331 distinct ids, none already logged); every
title screened, 26 abstracts read, four bodies.

- 2026, When Rerankers Work Together: Better and Faster Reranking without
  Joint Training (arXiv 2611.33844). Chains a cheap cached first-pass
  scorer in front of a stronger reranker to prune long contexts, with
  paired bootstrap intervals throughout. The part that bears here is a
  control in their appendix (A.9): on 612 held-out HotpotQA examples,
  Gemma 3 12B is given all annotated evidence, with distractors added up
  to a 50% token cap, so that only the distractors differ. Evidence alone
  is 67.65%; every way of choosing the distractors (random, BM25, MiniLM,
  cross-encoder, their own) gives 61.76 to 63.40, a 4.25 to 5.88 point
  cost with recall held fixed, and the choice of selector makes no
  significant difference. On 2Wiki (n=600) their cascade raises F1 0.527
  -> 0.568 [+0.004, +0.078]. For this work: it is the same direction as
  the A2 control (the single agent reading everything it retrieved, 0.032
  below its notebook) and Part A's gold-only intervention, measured on a
  larger reader with evidence fixed by construction rather than by
  pairing runs. It is a reason the round 2 to 4 wide reads (B4, B9) are
  conditional and should stay so: their gain is on reads whose notebook
  lacks the string, and the other reads would pay this cost. Its
  repair/breakage rates per stage removed are the form the B-arm tables
  already take. Cite with A2.
- 2026, Constraint-Aware Test-Time Scoring for LLM and VLM Candidate
  Selection (arXiv 2611.33161). Picks one of several sampled candidates
  behind hard vetoes and a weighted blend of soft scores, on code, robot
  plans and HotpotQA. On HotpotQA (50 distractor-split questions, 25
  bridge and 25 comparison, gold paragraphs always in the context) one of
  the three vetoes is "answer-question compatible": a regex check that
  yes/no questions get yes/no answers and entity questions entity-shaped
  ones, which is B2's guard as a filter over samples rather than a
  second read. The gain is where the first sample is often broken
  (gpt-oss-20B joint score 0.58 -> 0.79) and nil or negative elsewhere
  (Phi-4 0.735 -> 0.713, Gemma and Qwen within noise at n=50); per-task
  weights never beat uniform ones; no paired test. For this work: cite
  beside B2; it agrees with round 1, where the guard moved ircot (+0.022,
  0 lost) and the agent hardly (+0.004), because on the agent a yes or no
  to a span question mostly marked a notebook without the answer. At
  n=50 with the gold in every context it says nothing about that case.

## 2026-11-25

New and cross listings read (cs.IR 21, cs.CL 126, cs.AI 300 entries,
replacements not read; 375 distinct ids, none already logged); every
title screened, 18 abstracts read, two bodies.

- 2026, SOARS: System One Assisted Reranking for Agentic Search (arXiv
  2611.32917). A deep search agent's every search is reranked in one call
  by a small scorer that is given the agent's sub-query together with the
  original question, over a passage chosen from the long document rather
  than its first tokens. Six API backbones on BrowseComp-Plus and
  WebShaper, paired two-tailed t-tests: GPT-5.4 Mini 73.9 -> 84.7
  accuracy with searches 23 -> 14. They trace gold evidence through the
  trajectory as surfaced (returned by a search), previewed (its snippet
  inspected) and behavior (opened or cited) recall; for GPT-5.5 surfaced
  gold recall is already 94.4 and barely moves, previewed goes 72.9 ->
  88.7. The gain is evidence already returned that is now looked at, not
  new retrieval. For this work: their three recalls are the never
  retrieved / dropped / read places of `agent_losses`, and their gain
  sits in the middle place. The agent's keep step and lookup answer are
  given only the lookup as asked (`src/agent/orchestrator.py`, `asked`
  with #k filled), never the question, so on a plan that stops at the
  bridge entity (13 of the 32 dropped on explore, 24 Nov) the step that
  is shown the answer sentence judges it against a lookup the sentence
  does not answer. The question beside the lookup at the keep step costs
  no call and is not among B1 to B9. Their evidence is reranker recall
  with frontier sub-queries over web documents, not a 7B keep step over
  distractor pools, and more context could move a keep step either way,
  so an arm there would need its control on the questions whose lookups
  were right. Cite beside 2611.28519 for the dropped place.

## 2026-11-24

New and cross listings read (cs.IR 36, cs.CL 204, cs.AI 485 entries,
replacements not read; 615 distinct ids, none already logged); every
title screened, 12 abstracts read, four bodies.

- 2026, SupportChain: Trace-Calibrated Aggregation of Quote-Grounded
  Reasoning Chains for Multi-Hop RAG with Small Readers (arXiv
  2611.28519). Decomposes a question into single-hop sub-questions; each
  hop retrieves, quotes one sentence verbatim, labels it explicit or
  implied and binds a short answer; a final reader sees 5 passages plus
  the hop notes. A logistic model over 16 trace features scores each
  execution with no model call, and several executions are merged by the
  pooled reliability of those that agree, adding executions until support
  passes a threshold (MuSiQue 63.2 F1 at 8.8 calls against 63.0 at 16.9
  with all). Qwen3.5-9B, 1,000 questions per set, paired bootstrap; +3.2
  F1 over HippoRAG 2 on HotpotQA, +17.2 on MuSiQue. The final-step
  ablation is the part that bears on Stage 6b: hop notes without passages
  lose 4.9 / 2.5 / 8.4 F1, passages without notes gain 1.9 on HotpotQA
  and lose 4.6 on MuSiQue, and dropping the final reader for the last
  hop's answer loses 45.8 on 2Wiki. In decomposed MuSiQue dev the first
  failing hop had its support passage retrieved and bound to a wrong
  answer in 33.2% of questions, missing in 5.2%. Several candidates per
  hop, a learned hop scorer with backtracking and gold-decomposition plan
  examples gave no significant gain. For this work: it already does what
  B1 and B5 tried (the final read given hop answers beside evidence) and
  finds it worth something on HotpotQA only together with the passages,
  which is how B1 was built; B1 lost what it won here because the read
  then follows wrong lookups (23 Nov). Their remedy is several executions
  merged by agreement, which multiplies calls, against the agent's 7.8.
  Their "retrieved and bound to a wrong answer" is the dropped place of
  `agent_losses`, and its size against "missing" matches ours on hotpot
  (32 dropped against 28 never retrieved after round 4). Cite in the
  agent section as the nearest design; its 9B reader and pools of about
  10k passages are not our distractor pools.
- 2026, Beyond Evidence Coverage: Encoding-Time Access in Multi-Agent
  Systems (arXiv 2611.29107). Attention masks split 20 paragraphs over
  two logical workers in frozen Qwen3-4B, Qwen3-8B and Llama-3.1-8B, 200
  two-hop MuSiQue-Ans and 200 HotpotQA bridge questions. Blocking
  cross-worker access costs 5.6 / 6.8 F1 against full access; exposing
  only the other worker's supporting paragraph recovers 7.6 / 6.7, and an
  equal-token non-support control gains nothing detectable. Oracle
  support labels, no selector. For this work: a subagent reads its own
  lookup's sentences only, and the final read is the one place both hops'
  sentences meet; their result says the gain is the bridging sentence
  itself, not more text, which is what B9's null on one-sentence
  notebooks (0 lost, 5 won) and A2's full-context loss would predict. A
  token-matched control is the one to copy if a later arm hands a
  subagent the earlier lookup's sentences.
- 2026, Can Search Agents Correct Their Own Errors? Evaluating
  Retrieval, Evidence Delivery, and Answer Completion (arXiv 2611.30243).
  BrowseComp-Plus, four open checkpoints, 709 questions: each model's own
  wrong closed-book answer is replayed as a prior, then what evidence
  reaches it is controlled. A confident assistant prior cut one model's
  paired accuracy by 16.1 points with the answer-bearing passage in
  context; gold at rank 1 often left the decisive page unopened, while
  delivering the passage beat neutral delivery by 51.0 and 22.4 points.
  For this work: the same separation as `agent_losses` (never retrieved,
  retrieved and not kept, read and still wrong), on a harder benchmark,
  and a second instance of the 23 Nov count (the read follows a wrong
  lookup with the right sentence in front of it about a third of the
  time on bridge questions). The search-agent samples are about 100
  questions each.
- 2026, CO-GRAFT: Attributing Reinforcement Learning Gains in Search
  Agents via Role-Level Policy Grafting (arXiv 2611.31185). Search-R1
  trajectories split into four roles (reasoning, search-or-answer,
  query, answer extraction), each grafted between the RL agent and its
  initialization over all 16 assignments with live retrieval; Shapley
  shares of the EM gain on NQ and HotpotQA, Qwen2.5 and Llama-3.2 up to
  7B. The best fixed search budget matches the learned stopping within 1
  EM point, and under lenient scoring the answer role's credit collapses
  for Qwen2.5 (much of its EM gain is format). For this work: a learned
  per-question stop is not worth more than a fixed budget, in line with
  the stop audit and with B3 (one search per lookup, -0.048); and answer
  form moves EM, as the 26 of 71 hand-read wrong answers of 17 Nov that
  were the gold under another form. Cite beside the stop audit.

## 2026-11-23

New and cross listings read (cs.IR 8, cs.CL 91, cs.AI 214 entries,
replacements not read; 265 distinct ids, none already logged); every
title screened, 16 abstracts read, three bodies.

- 2026, Do Senior Agents Do Their Job? Measuring Role Integrity in How
  LLM Agents Use Subordinate Material (arXiv 2611.27139). A senior agent
  turns subordinates' material into a decision, with one property of
  that material changed and the case held fixed: eight models, over
  12,000 episodes, three hierarchies (area chair and program chair over
  reviews, a judge over counsel, a committee chair relaying witnesses).
  A false procedural fact planted in one counsel's excerpt, with the
  correct record in front of the judge, is adopted in 111 of 3,832
  rulings (2.9%, CI [2.0, 3.9]), 81 of them from three open models; the
  authors read that as the error rarely reaching the ruling when the
  record is there, not as evidence that the judge checked it. A generic
  majority against the paper's outcome carries the decision about half
  the time, and the second tier mostly passes on what the first did.
  Witnesses' stated limitations are dropped in 20% to 65% of cited
  claims. Telling the senior agent its duties raises explicit correction
  of the planted error without changing how often it is adopted, and
  also moves the control arms. For Stage 6b: B1 and B5 showed the final
  read repeating a lookup's answer (25 of B1's 30 losses, 10 of B5's
  12); their split is what is not yet counted here. From the committed
  traces with no model: among final answers that repeat a wrong lookup
  answer, how many had the gold string in what the final read was given
  (the record present, as in their court arm) against absent. If most
  had it, the loss sits in the read's use of the notebook; if few, it
  is a lookup failure passed on. An instruction to the final read to
  check each lookup answer against its sentences would be an arm, and
  their result says to score it on questions whose lookups were right
  as well, since such prompts move the controls. Cite in the agent
  section beside 2611.17763 and 2611.18642.

## 2026-11-20

New and cross listings read (cs.IR 21, cs.CL 96, cs.AI 252 entries,
replacements not read; 313 distinct ids, none already logged); every
title screened, 18 abstracts read, four bodies.

- 2026, FinVeriQA: Financial Research Agents for Question Answering:
  Routing, Retrieval, MCP Tool Use, and Provenance-Aware Evidence
  Verification (arXiv 2611.25071). A multi-agent finance QA prototype
  with Mistral-7B as the writer and a validator that checks cited ids
  and figures against the notes the answer was written from. With one
  figure corrupted in the shared evidence, self-consistency agreement
  stays at 0.55-0.59 while accuracy falls from 0.50 to 0.00; a check
  against the shared evidence flags 35% [0.23, 0.47] of Mistral-7B's
  corrupted answers, a check against the original passage 77% [0.65,
  0.87] (DeepSeek-R1-8B: 68% against 90%). The second check reads the
  uncorrupted source, so it is an upper bound. For B6: its test asks
  whether the answer string is in the sentences it was read from, which
  is a check against the shared evidence in their sense. A chain that
  went to the wrong entity at its first lookup hands the final read
  sentences about that entity, and a wrong answer read from them passes
  the test. The count to take from the traces: among the wrong answers
  B6 left alone (string in the context), how many were read from a
  notebook built on an off-path lookup (`first_break` off_path). Cite
  beside the guard results; it is not finance-specific in what matters
  here.
- 2026, How Much Should an Agent Remember? Deployment Lessons from
  Self-Distilled Memory for LLM Agents (arXiv 2611.26361). Lessons
  mined from an agent's own trajectories are merged into guidelines with
  support counts and put into the prompt, on AppWorld. What memory buys
  depends on the model: DeepSeek-V3.2 79.8 -> 89.3 with all 191
  guidelines; gpt-oss-120b 39.9 -> 51.2 with all, 55.4 with about 29
  selected; GLM-5 flat at 87.5; Gemma-4-31B "too weak to apply memory".
  Two identical gpt-oss runs scored 56.0 and 54.8, about 32 of 168 tasks
  flip between identical runs, a high-support guideline was wrong and
  caused a regression, and an early null came from a write-path bug that
  kept the store at its seed. Against ACE most of the headline gap was
  scaffold. The closest published account to the five closed memory
  gates, and it reads a null on one 7B model as expected rather than odd.
  For the write-up of the gates: say per gate that the store grew and was
  read (store size, how often a lesson was injected), and put the
  run-to-run noise beside each difference. On this branch the runs
  repeat exactly (Stage 6b), so the noise there is selection noise over
  questions, not sampling; that should be said, since their flip count
  does not transfer. Cite in the negative results.
- 2026, Forget Freely, Grep Later: Lossless, Index-Free Memory for
  Long-Horizon LLM Agents (arXiv 2611.25123). Qwen3.5-9B trained with RL
  under five context strategies; keeping an append-only plain-text log
  of the whole history with a grep tool beside a lossy summary reaches
  95-97% on ContextBench against at most 21% for summarization or
  observation masking, +8.8 points over summarization on BCP-Multi, and
  0.9 on AMA-Bench after RL, where the summary keeps what the questions
  need. The keep step is such a lossy summary, and dropped answers are
  the case where the log should matter. B4 (the guard's wide second read)
  and B9 (thin notebooks read everything retrieved) already hand the
  final read what was not kept, conditionally, and won 17 and 5 questions
  on 1000; the paper's own result (the gap closes when the summary keeps
  what is needed) is the same shape as A2, where reading everything on
  every question cost 0.032. Cite with the dropped-answer counts.

## 2026-11-19

New and cross listings read (cs.IR 13, cs.CL 72, cs.AI 230 entries,
replacements not read; 277 distinct ids, none already logged); every
title screened, 14 abstracts read, four bodies.

- 2026, Safe to Omit, Worth Omitting? Keeping the Answer and Cutting
  Latency When an LLM Agent Skips Another's Message (arXiv 2611.23570).
  A receiver agent with and without a helper's message, on OpenBookQA,
  ARC-Challenge, MMLU-Pro (and SQuAD, GSM8K) with Qwen pairs. The part
  that matters here is a control: the receiver rerun on inputs with no
  answer-specific content (the options rotated by one, a message written
  for another question), resampled to change as many answers as the real
  message did. Such a null reproduces a median 76% [68, 89] of the
  oracle's gain over the receiver alone (85% stratified by whether the
  receiver was right), so oracle headroom over two paths is weak evidence
  that the second path carries anything. Skipping is gated on the
  receiver's own confidence, with a threshold certified by an exact
  binomial test so that at most 5% of skipped answers change; in a
  prospective test a verifier is skipped on 39.9% of 2,000 sealed
  questions keeping 12.55 of its 12.80 points. No multi-hop QA or
  retrieval. For Stage 6b: point 2 of the traces reads "final-or-last
  would be 0.592" and the 17 Nov read counts 24 of 136 where a lookup's
  answer equals the gold; both are oracle headroom of exactly this kind,
  and B1/B5 not being kept is what the paper would predict if much of it
  is answer volatility. Before a further arm is built on that headroom
  (the 5 bridge and 4 comparison questions), the matching null is a
  count I can take without a model: final-or-X where X is the lookup
  answer of another question of the same shape, against final-or-last.
  The same applies to reading B2/B4's wins as the second read's content
  rather than a second draw. Cite in the agent section beside
  2611.21651.
- 2026, Evidence-Based Credit Assignment for Search-Augmented Language
  Models (arXiv 2611.23824). Search-R1-style GRPO with an extra
  training-only reward: the length-normalized log-likelihood of the
  shortest gold alias under a frozen copy of the policy, given only the
  question and the deduplicated documents retrieved so far (no thoughts,
  no queries). E5-base-v2 over Wikipedia 2018, top-3 per search,
  Qwen2.5-7B-Instruct: EM over outcome-only GRPO on HotpotQA 38.96 ->
  43.05, 2Wiki 36.74 -> 39.35, MuSiQue 13.49 -> 16.88, Bamboogle 32.00
  -> 40.00. The authors call the single alias "an imperfect proxy" and
  do not report how the score relates to final correctness. Nothing
  here is trained, so the method does not transfer; two things do. The
  numbers are a published 7B trained search agent on our three sets
  (open Wikipedia, so not the same task as our pools) to set beside the
  4 Nov agent in the agent section. And the evidence-only score is a
  graded form of the exact string test behind "dropped" and "read",
  which the 17 Nov read showed undercounts (about 26 of 71 the gold
  under another form): scored on a lookup's shown list against its kept
  notebook, it would say how much answer support a keep step throws
  away without hand reading. It would be read by the same 7B, so it
  measures support for this reader, not sufficiency.

## 2026-11-18

New and cross listings read (cs.IR 20, cs.CL 102, cs.AI 259 entries,
replacements not read; 324 distinct ids, none already logged); every
title screened, 14 abstracts read, three bodies.

- 2026, Multi-Agent Memory Inconsistency: Where Factual Conflicts
  Disappear in LLM Agents (arXiv 2611.22245). Planted factual conflicts
  in document-review tasks, a lead agent with and without required
  delegation to workers, an evidence-flow profiler that follows each
  claim from source read to worker report to the lead's answer.
  Delegation retrieves both conflicting claims more often (50.2% ->
  68.7%) and detects the conflict less (16.2% -> 13.2%). The loss is at
  the handoff: workers that read only one side omit one or both claims
  in 73.2% of split cases against 50.5% when one worker reads both, and
  a lead flags 72.2% of conflicts that one report supplies whole against
  17.1% when the two arrive in separate reports. Not QA, but it is the
  same shape as two things on this branch: dropped answers lost at the
  last keep step after the subagent was shown the sentence ("From the
  traces", 16 Nov), and comparison questions planned as parallel
  lookups, where each subagent sees one side and the final read gets
  the two notebooks. Their split/same cohort is a count I can take from
  the committed traces with no model: for comparison questions, whether
  the sentences for both compared things ended in one lookup's notebook
  or in two, against EM. Cite in the agent section beside 2611.18642.
- 2026, Consistency Is Not Correction: Separating Confidence,
  Abstention, and Recovery in LLM Agents (arXiv 2611.21651). Splits a
  confidence gate's value into recoveries minus harms and notes that a
  gate which only replaces a proposal can act only on the base policy's
  errors, so the error count caps the discordant pairs; it recommends
  publishing that budget against the discordant count a paired test
  needs, and the gate's firing rate, before spending generation. This
  is what the plan already does for the guard and its second reads (the
  bounds written before rounds 1-3, firing counts in every round), so
  nothing changes; it is a citation for the method, and a reminder that
  B2/B4/B6 on the agent won 5, 17 and 12 questions where they fired
  on 30 final reads, 125 questions and 390 reads (round 1 explore,
  rounds 2 and 3 pooled).
- 2026, Done, But Still Working: Anytime Evaluation of When Coding
  Agents Should Stop (arXiv 2611.22901). Stopping rules evaluated by
  replaying recorded runs and scoring intermediate states, paired and
  without new trajectories, valid only for policies that stop or pick an
  earlier state and only where replay preserves the state; a
  preregistered replication saves 23% of cost and fails its
  non-inferiority test. For Stage 6b: a lookup's second search is a
  stopping decision (89% search twice), and the traces hold the keep
  step after each search, so "answer after the first search when the
  first keep already holds X" can be read from committed traces only to
  the extent the first keep's output is what the lookup would have
  answered from; the answer read after the first search is not in the
  trace, so this is a bound, not a replay. B3 (one search always, -0.048)
  says the unconditional rule loses; a conditional one has not been
  counted.
- 2026, The Resolution Hypothesis: Agent Evolution's Key Is Identifying
  Improvements (arXiv 2611.23068). Over seven agent-evolution methods
  and six models, helpful candidate prompts, skills and memories are
  proposed, but selection on noisy scores is no better than random at
  telling them from harmful ones, and method margins of a few points are
  smaller than two runs of the same method apart. Cite for why Stage 6b
  keeps changes by a written rule on fixed folds and confirms once.
  Here the runs repeat exactly (temperature 0, identical completions
  where a flag does not fire), so run-to-run noise is not ours; question
  sampling is, which is the 3 to 4 points one fold resolves.
- 2026, Surfacing Disagreement Beats Resolving It: A Gated Ablation
  Study of Provenance-Weighted Memory for Multi-Agent Debate (arXiv
  2611.22461). Five memory mechanisms removed one at a time, each gated
  on a threshold declared beforehand; one survives (passing the ranked
  conflict set rather than one winning fact, +0.340 F1), two cost
  accuracy, and a harness cap first hid three quarters of the planted
  contradictions. For the memory study's write-up, a published example
  of the same gated, mostly-negative design as the five closed gates,
  and of a harness bound found only after the first measurement. Cite
  in the memory section.

## 2026-11-17

New and cross listings read (cs.IR 36, cs.CL 236, cs.AI 428 entries,
replacements not read; 601 distinct ids, none already logged); every
title screened, 31 abstracts read, four bodies.

- 2026, DetouR: Plugging Association Routes into Search Agents for
  Multi-hop Question Answering (arXiv 2611.19967). Adds no search and no
  model call to an existing agent. Two parts: (1) a follow-up query that
  nearly repeats an earlier one (content-word Jaccard at least 0.8) is
  replaced by a query for a page linked from evidence already retrieved;
  (2) the reader's ten passages are chosen by personalized PageRank over
  the hyperlinks among the retrieved passages, seeded at the pages the
  question names. Setup: BM25, Qwen2.5-7B reader, 1,500 dev questions
  each of HotpotQA and 2Wiki, four agents (IRCoT, ReAct, Search-R1 and a
  plan-then-search agent). Mean EM rises 40.6 -> 42.0 on HotpotQA and
  31.6 -> 35.6 on 2Wiki; most of it comes from the context selection.
  Two of its side results bear on this work. A per-passage 7B relevance
  judge, which is the agent's keep step in another form, drops gold pages
  the question does not name; a reranker keeps only 81.2% of those on
  2Wiki against 97.8% for the link-based choice. And in an appendix, a
  selection that gave the same ten passages in another order lost answers
  that putting the order back mostly recovered (53 of 71). Their wrong
  answers split much as ours do: retrieved and left out of the context
  is rare (1.2% and 1.9%), and a complete context is read right only
  43.8% and 51.3% of the time. For Stage 6b: the order result is the
  reason "From the traces" asks for a same-list-other-order control
  before the keep step's position effect is read as anything; a keep
  rule from structure (a candidate's title named in a kept sentence or in
  the question), conditional like B4, is an arm the plan has not listed;
  and their IRCoT at 43-45 EM is a published point of comparison for our
  ircot on the same set and reader size. Cite in the agent section.
- 2026, Agents Cannot Hand Over What They Have Not Yet Understood (arXiv
  2611.18642). One agent with its full history against a relay of agents,
  each inheriting a 300-character note, over 56 rule-discovery worlds and
  six models: the relay learns less for every model (19% to 48% of what
  history gives is lost in the notes), the loss sits in summarizing a
  summary rather than in changing agents, letting the note's writer read
  the full record recovers most of it, and telling the writer to record
  evidence or keep a ledger changes little. Not QA. Cite beside B1 and B5
  (the final read follows a lookup's compressed answer once it is handed
  one) and B4 (the second read gets the retrieved record, not the
  notebook). Its null on writer instructions is one more reason not to
  spend an arm on rewording the keep prompt.

## 2026-11-16

New and cross listings read (cs.IR 7, cs.CL 61, cs.AI 164 entries,
replacements not read; 204 distinct ids); every title screened, 11
abstracts read, three of the four below searched in the body for their
numbers.

- 2026, More Agents, More Samples, or More Thinking? (arXiv 2611.17610).
  A synthesis of nine evaluations, 516 multi-agent configurations, each
  contrast labelled by its baseline: a single greedy pass (A), a baseline
  matched on sample count (B), on resource budget (C), or a frontier (D),
  with a six-part resource vector (tokens, rounds, samples, tool and
  retrieval calls among them) and a verification state per part.
  Against matched baselines multi-agent accuracy averages -0.042 and is
  at or below the baseline in 74% of contrasts; going from a greedy to a
  sampled baseline alone moves the difference by -0.038. The one HotpotQA
  row is +0.040 over 4 contrasts. Their argument for when there is a
  return: partitioned evidence, external verification or error diversity,
  since agents that see the same evidence add nothing by talking. For
  Stage 6b this is a check on how the agent's margin is written: the main
  agent against ircot is 7.4 calls against 2.8, a category A contrast in
  their terms, and nothing in the plan yet holds the budget fixed (ircot
  or the single agent at the agent's call count). The main agent's
  subagents do read partitioned evidence (each its own searches and
  notebook), which is the condition they name, so the comparison is
  worth making rather than assumed away. Cite in the agent section's
  cost paragraph, and report calls, prompt tokens and searches per
  question beside every agent number, which the paired table already
  half does.
- 2026, When Should LLM Agents Forget? (arXiv 2611.17338). Hard deletion
  of facts a resolver labels stale, against keeping everything, under
  controlled resolver error on a 530-item diagnostic: at perfect
  resolution hard-drop gains +0.19 to +0.23, at the lowest reliability
  it loses 0.18, and in paired targeted interventions dropping a
  query-critical fact costs much more than keeping a stale one; a gate
  chosen on a frozen 102-item calibration half reaches 0.655 against
  0.641 always-drop and 0.662 oracle. The agent's keep step is the same
  hard filter one level down: the 53 dropped answers on explore are
  query-critical sentences the subagent saw and did not keep, and B4's
  wide second read is a soft-retention fallback that fires only on a
  yes/no reply. Their asymmetry is what the round 2 numbers already
  showed (12 of the 17 wins were dropped strings, 3 losses where the
  wider context offered a related entity). It argues for counting the
  keep step's false drops directly, which the traces allow without a
  model (From the traces, Stage 6b).
- 2026, Knowledge After Collapse (arXiv 2611.17763). Freezes a dialogue at
  the first adoption of a planted false answer and branches probes from
  that exact history: on 46 selected adoption events with Llama 3.2 3B,
  16/46 right under the full history against 42/46 when the history is
  replaced by the question and a neutral acknowledgment; the matching
  contrasts for the Qwen and DeepSeek checkpoints do not survive
  correction, and twelve pressure templates move adoption a lot. This
  is the B1 / B5 finding from the outside: once a wrong lookup's answer
  is in the final read's context, the read follows it (25 of the 30 B1
  losses, 10 of the 12 B5 losses repeat a lookup's answer). Their
  branch-from-the-same-state design is what the plan already does by
  having the runs repeat exactly up to the final read; nothing to
  change, one citation for the notes paragraph.
- 2026, CarryOn (arXiv 2611.17808). A context manager for long-horizon
  tool agents that keeps a compact state plus source-linked evidence,
  chosen by a learned selector with no extra model calls, and reports
  cost per success beside success (AppWorld, OfficeBench, Tau2; 75.7%
  macro success, +6.7 over the best baseline). Abstract only. The keep
  step here is a model call per search; a selector that needs no call is
  a different design, not run. The one thing to take is the reporting:
  calls per correct answer is a single number that puts the agent's 7.4
  calls and ircot's 2.8 on one scale.

## 2026-11-13

Listings read in full (cs.IR 41, cs.CL 237, cs.AI 537 entries, replacements
included; 690 distinct ids); every title screened, 24 abstracts read, the
five below read in the body (the sixth body, Skill Adapter, is in the
set-aside list).

- Shang, Ge and Guo 2026, GraphSkillAA (arXiv 2609.20455, v3 of
  yesterday). Skills as graph nodes with three addressable fields,
  when_to_use, how_to_use and avoid, plus prereq / enhance edges; the
  student logs which nodes and edges it used; after a failure a frozen
  teacher contrasts it with related successes from the same four-example
  group and routes the repair to one field (a missed activation extends
  only when_to_use, a missing exclusion boundary completes only avoid, an
  execution lapse or insufficient evidence returns NO_PATCH); each repair
  group is retested on the examples whose usage touched the edited object
  (Local Gate) and the merged graph on the whole update pool (Big Gate),
  with rollback by group or by epoch. SearchQA, LiveMath, DocVQA, three
  seeds. GPT-5.6-sol on SearchQA: no skill 66.0, flat skill text 72.5,
  GraphSkillAA 81.5. Ablations (six-setting means): hiding when_to_use and
  avoid at use time with the optimised graph fixed costs 9.4 points (81.5
  to 70.5 on SearchQA, 66.7 to 42.7 on LiveMath), generic failure
  summaries in place of the structured attribution cost 8.3, no Local Gate
  4.9, no edges 1.8; merged candidates that passed local retest still
  regress 3.02-9.86% of out-of-scope examples. This is the plan's narrow /
  expand / exception step written as a routing table over text fields and
  revised offline in epochs with a gold verifier: the applicability
  predicate is prose that the student judges in context at use time, not
  a boundary over features, and the 9.4-point ablation measures showing
  the conditions, not learning them (the conditions are hidden, not
  unlearned). Nothing is compared against a shared router or a scalar
  utility, and nothing moves online as contradicting cases arrive. Cite
  beside Falsification-Gated Self-Evolution as the second published form
  of the static-conditions-with-refit baseline, and its NO_PATCH route is
  the one thing my version-1 memory lacked: an explicit decision that a
  failure was a lapse and writes nothing.
- Guo et al. 2026, MemCredit (arXiv 2611.15600). Per-memory decision
  utility defined by intervention: replay the same environment state with
  and without one memory under a frozen policy and fixed reference
  context, and take the change in return; 1,041 such interventions over
  45 ALFWorld tasks, then a lightweight estimator over state descriptors,
  memory content and failure cues is fitted to the credits and used at
  inference to arbitrate a relevance-recalled candidate pool under a token
  budget. The analysis is the part that matters here: 86.9% of
  interventions change nothing, mean credit 0.054, failure-context mean
  0.176 against 0.029 elsewhere, and semantic relevance against utility
  has Spearman -0.011 overall (-0.191 on the dense subset, +0.135 on the
  broad one). Task-disjoint prediction of the credit: relevance-only
  features Spearman 0.097 / AUROC 0.483, failure-only 0.184 / 0.658, full
  0.220 / AUROC 0.744, shuffled labels +0.048. 134 unseen ALFWorld tasks,
  Qwen3.6-27B policy, 500-token memory budget: BM25 memory 65.67 SR@50,
  dense 71.64, failure-aware 70.15, state-aware 76.12, MemArbiter 82.84,
  MemCredit 86.57 (90.30 at 750 tokens against BM25 81.34); a hybrid that
  mixes relevance into the final ranking drops to 78.36, and removing the
  explicit failure/state indicators from the estimator raises it from
  84.33 to 86.57, so the gain is not a failure shortcut. WebShop 0.612
  against MemArbiter 0.586 at 152 against 428 memory tokens. For me this
  is the shared router over gold-free state features, fitted offline to
  exact per-(memory, situation) credits, and it works: Spearman 0.220 and
  AUROC 0.744 against shuffled labels at 0.048 is the positive result my
  shuffled-reveal control did not produce. The 86.9% zero-utility share
  is the number I have not reported and should, before any boundary is
  fitted: the fraction of (lesson, question) pairs on which applying the
  lesson changes the retrieval outcome at all. If mine is of that order,
  the "no region of the feature space" result is a sparse-label problem
  as much as an absence, and the Stage 5 shared router should be given an
  offline fit to the exact credits as its ceiling before the online
  version is judged. Cite as the state-conditioned per-memory utility
  baseline (a scalar utility that depends on the situation, so it sits
  between my scalar-utility arm and the shared router).
- Abbas, Zia and Windridge 2026, Cited but Unused (arXiv 2611.17161).
  Parametric provenance by counterfactual value substitution: a value
  present in both answer and retrieved passages is replaced in every
  passage, titles included, and the question re-asked; a model that
  repeats the original answered from memory. ASQA, GTR top-5, 800
  questions, ALCE prompts; Qwen2.5-Instruct 0.5B to 14B and
  Llama-3.1-8B. Parametric rate 1.2% at 0.5B rising to 13.3% at 14B,
  Qwen2.5-7B 8.2% [6.0, 11.2] (4.6% with a near substitution, 16.3% far),
  Llama-3.1-8B 15.7%; ELI5 4.5% and QAMPARI 2.4% on the 7B. Parametric
  claims carry a citation as often as contextual ones (35/35 at 7B), so
  NLI support checking is at chance on every model (AUROC intervals all
  contain 0.5, also when restricted to the cited passage). Across ten
  attribution methods the signal is the change in the answer token's
  distribution when context is removed (mean AUROC 0.79; leave-one-out
  0.61; any quantity computed with the context present is at chance);
  asked with no context the model produces the value for 33-84% of
  parametric claims against 10-60% of contextual ones, and among claims
  it already knew 13.2% are parametric against 2.9%. Flagging does not
  pay at these base rates (precision peaks at 0.45). One artefact to copy
  into my own arms: substituting in passage bodies but not titles left
  the true value visible in 31-95% of cases and inflated the rate about
  twofold. For Part A this is a parametric-rate yardstick for my exact
  reader family on single-hop questions with the evidence present but
  contradicted: 8.2% for Qwen2.5-7B beside CARL's 7% on musique and
  SELD's one in five, and the within-family rise from 1.2% to 13.3% says
  the cell should grow with reader size, which is a check I can run at 3B
  and 7B. Two consequences for Stage 5c: any detector of the illusion
  cell read off the reader's with-context confidence is reading a
  quantity they show carries no provenance information, so the no-context
  log-probability of the produced answer is the feature to compute; and
  my reader-cut arms must verify the answer value does not survive in a
  paragraph title or the question after the gold sentence is removed.
  Cite with SELD and CARL in the cell's write-up.
- Pothuru, Setty and Vidra 2026, AgenticRAG-FP (arXiv 2608.20627, v2 of
  Nov 10). Causal failure attribution for multi-hop agentic RAG: a
  certified fault (empty, irrelevant, false-premise or stale evidence,
  query drift, or one corrupted fact span) is injected at hop k, the
  agent re-executes the suffix, and diagnosers are scored on whether they
  name hop k among trajectories that stay wrong. Three-hop MuSiQue, dense
  retrieval, Claude Haiku 4.5: gold-answer-coverage localisation
  (Doctor-RAG style) is 0.91 at hop 1 and 0.00 at hops 2 and 3 (n 43, 36,
  21) because it predicts hop 1 in 96% of failures, an earliest-hop rule
  no better than the always-hop-1 prior; an LLM judge and frozen-hop
  repair reach only 0.25-0.48 at hops 2 and 3. Content faults pooled over
  GPT-4o-mini and Haiku on HotpotQA and MuSiQue with BM25, depth 2 (n
  51): coverage 0.00, judge 0.49, frozen-hop repair 0.59, suffix
  regeneration 0.14. Recovery (corrupted trajectory still answers
  correctly) is 0.71 and 0.70 at depths 1 and 2 and 0.27 at depth 3; a
  corrupted answer fact is absorbed into the answer in 15% of cases, a
  corrupted bridge entity in 7%, a salient entity in 0%; the dense
  HotpotQA sweep had 9 and 2 failed trajectories because the agent
  recovered nearly every injected fault. Two things for me. My failure
  typing (`src/memory/failures.py`) assigns the hop from gold per-hop
  hit/miss, which is coverage localisation: after a hop-1 miss the later
  hops' misses are downstream consequences, so "bridge miss" against
  "named miss" is partly an earliest-miss artefact, and the Stage 3 item
  should say the hop label is observational while theirs is an
  intervention label; the lesson-level consequence is that a lesson keyed
  to a later hop is fitted on a population whose cause is often earlier.
  Second, their 0.70 recovery and 7% bridge absorption are the illusion
  cell measured by intervention on musique and hotpot with an agentic
  retriever (the context is damaged and the answer is still right), the
  same shape as my bridge-drop arm leaving EM level on hotpot, and the
  near-total recovery on hotpot is one more reason the hotpot stream has
  no headroom for a memory to find. Cite in the Stage 3 failure-typing
  item beside Beesetty, and in the Part A write-up with SELD.
- Wu, Liang and Li 2026, SAG2 (arXiv 2610.22588, v2 of Nov 10).
  Embedding-free multi-hop retrieval: a BM25 (SQLite FTS5) index built
  without any model call, a decision model that scores whether each
  candidate supplies an answer-chain fact given the question and the
  passages already selected, and two rounds in which the top seeds' rare
  terms retrieve unvisited passages. HippoRAG's 1,000-question subsets of
  MuSiQue, 2Wiki and HotpotQA with corpora of 11,656, 6,119 and 9,811
  passages: Recall@10 86.62, 97.43 and 99.00 against BM25 54.50, 71.58
  and 86.95, NV-Embed-v2 77.27, 80.75 and 97.70, HippoRAG 2 73.76, 93.40,
  97.15. MuSiQue ablation: scoring the BM25 pool alone adds 13.43 R@10,
  removing the shared context from the scorer costs 10.37, scoring an
  enlarged BM25 pool with the same number of judgments and no expansion
  stays 16.80 below. For me this is the retrieval ceiling on my three
  datasets in a small-corpus setting (not full-wiki, so not my numbers,
  but the same questions): hotpot and 2wiki are at 99 and 97 by a lexical
  index plus a reranker that sees the hop-1 passage, and the remaining
  musique misses are last-hop passages that share no term with anything
  activated (1.9% of supporting passages; 88.1% of lost four-hop last
  hops). The retrieval-level outcome table should quote these as the
  attainable ceiling per dataset, and the finding that the gain is in the
  later-hop passage, conditional on the earlier one, is the argument for
  the small graph arm in Part B being a context-conditioned reranker
  rather than another retriever: that is where the headroom is, and no
  per-question choice among bm25 / dense / hybrid gets at it.

Seen and set aside: 2611.17007 Skill Adapter (per-skill adapters that
carry their own applicability conditions, selected by a GRPO-trained
router from the current subtask and feedback, re-checked when inputs
arrive; ALFWorld 95.48 against SkillRL 87.14, routing policy alone 65.28
mean against 71.86 full; conditions are written text, nothing revised from
outcomes, not on my sets), 2611.16053 Wayfinder (resource router updated
online from the documents the downstream agent cites, beats contextual
bandit baselines when resources overlap; NFCorpus / FEVER testbeds, not
retrieval QA), 2611.14654 (a truthful note beside a preserved error raises
a receiver's recovery 51% to 66% while a clean-looking completed action
lowers it 50% to 44%, AgentCE-Bench: evidence for the "hand over the
failure episode, not the lesson" arm from the WikiTrace entry),
2611.16378 EGE (statistical gate for adopting self-generated updates,
fresh paired audits and non-inferiority tests; Monte Carlo only, no
agent), 2611.15572 (fine-tuning a decision head from logged bandit
feedback; proper score on the chosen action beats confirmed-answers-only
by 2.6 points on Banking77; no retrieval), 2611.15463 TRACE (source-level
counterfactual audit of audio-language models: 6.3% of correct answers
score the target-absent view at or above a target-present one; the Part A
audit in another modality), 2610.34872 (conformal claim filtering in
agentic RAG on HotpotQA; factual support against coverage, no retrieval
numbers), 2611.17068 MAPE and 2611.17316 CoReMem (memory designs evolved
or valued by next-task counterfactuals on LoCoMo and ChainSWE),
2611.16366 CURATOR (joint evidence-span selection with a decision model;
no numbers in the abstract), 2611.17241 Ballad (bandit over LLMs for
heuristic search, non-stationary rewards).

## 2026-11-11

Listings read in full (cs.IR 29, cs.CL 178, cs.AI 381 entries, replacements
included; 501 distinct ids); every title screened, about sixty abstracts
read, the four below read in the body.

- Tang et al. 2026, Falsification-Gated Self-Evolution (arXiv 2611.14326).
  Each candidate lesson is a structured hypothesis: a precondition, a
  behaviour change, an expected effect and a verifier. It is applied in a
  temporary state and scored on three probe sets before anything is
  written: target-transfer probes (does it help where it should),
  falsification probes (contrastive and archived cases where it should
  not fire) and a regression archive (solved tasks it must not break);
  then committed, refined or rejected by measured gain and risk. Scope
  refinement is the precondition refit on the probe outcomes, positives
  and negatives, with a complexity penalty, on a development split, with
  fresh probes for the final commit. WebArena 39.8, AppWorld 78.8,
  tau-retail 0.724; falsification failures 5.0% against 18.6% without the
  falsification probes, harmful commits 3.6% against 10.6%, regression
  damage 1.3% against 5.2% without the archive; dropping scope refinement
  costs 2.7-3.4 points on the task metrics, and an LLM-judge gate in
  place of the verifier probes costs 3.1-4.7. So a per-lesson applicability
  boundary fit from where the lesson helped and where it was falsified is
  in print, with the ablation that says the boundary is worth about three
  points on their tasks; the plan's Stage 4 to 5 step (a predicate per
  lesson, then narrowed on exceptions) is their scope refinement, and the
  item should say so. What stays open for me: their probes are run before
  the commit and the boundary is fixed after it (post-commit monitoring
  only retires), so a boundary that keeps moving as contradicting
  questions arrive in the stream, and whether that beats the one-shot
  refit, is not tested there; and every probe needs a verifier, which on
  retrieval is the gold label I have and an agent in the wild does not.
  Their no-falsification arm (commit whatever improved the source
  episode) is my version-1 memory. Cite as the strongest published form
  of the static-conditions baseline with a learned, refit precondition.
- Lee et al. 2026, WikiTrace (arXiv 2611.14320). Names what A5 saw:
  memory-induced degradation, an agent failing a task it solves without
  memory because it follows a wrong lesson or misapplies a right one.
  Lessons are kept with a link to the summary of why their trajectory
  succeeded or failed and to the raw trajectory, and the agent descends
  to the source when an insight lacks detail, conflicts with another or
  came from a failure. Eight suites over five benchmarks (ALFWorld,
  ScienceWorld, WebShop, AppWorld, tau-bench retail), DeepSeek-V4-Flash,
  three trials. No memory averages 79.5, the same insights handed over
  alone 87.0, WikiTrace 90.2 (+3.2 over the insights-alone arm, which is
  the matched control), and regression (tasks lost against no memory)
  goes 6.5% to 4.5%; it is the only memory arm at or above no memory on
  every suite, and the degradation causes are judge-labelled. For me the
  number is the regression rate as a reported endpoint beside the gain:
  my A5 table has the EM difference only, and the share of exploration
  questions the region memory loses against no memory is in the paired
  csv and should be in the plan with the gain. Their mechanism (check the
  lesson against its source before acting) is an applicability check made
  by the agent at use time instead of a boundary learned in advance, and
  it is the cheapest comparison arm I do not have: hand the subagent the
  failure episode a lesson came from, not the lesson. Cite beside
  frozen-weight self-improvement; both are lessons-from-failures with the
  "same insights" control.
- Lei and Liu 2026, SELD (arXiv 2611.12903). Silent evidence loss: a
  context edit removes the key evidence and the reader's answer does not
  change. SEL-Pairs is built from hotpot, 2wiki and musique: every
  evidence deletion is matched by a control deletion of exactly the same
  token length from the same context, as single sentences and inside
  LLMLingua-2 and Provence outputs, so a detector cannot win by noticing
  that the context got shorter. In their development data a key-sentence
  deletion and an equally long control deletion both leave the answer
  unchanged in 63-78% of pairs, and on musique about one in five correct
  answers comes back under an officially unanswerable context. The
  detector reads the shift in the reader's preference among the answers
  it did not give; 83% of the evidence-removing edits identified against
  70% for the best baseline, five readers. For Part A this is the cell
  measured by intervention instead of by gold labels: their 63-78% is
  "answer unchanged when a gold sentence is cut" on the same three sets,
  which is what my answer-only and bridge-only arms measured for one
  sentence at a time (dropping the bridge left EM level on hotpot), and
  their one-in-five on musique is a parametric-rate yardstick beside
  CARL's 7%. Cite in the cell's write-up with ChainCheck, and the
  length-matched control deletion is the control the reader-cut arms of
  Stage 5c should have had.
- Rayeed, Stewart and Ma 2026, CLADE (arXiv 2611.14355). Passages that
  name the broader family of the answer and not the answer itself
  (resolvable insufficiency): readers answer from them rather than
  abstain, abstention down 13.8 points against uninformative passages,
  the guesses wrong about half the time, and a counterfactual edit (family
  name in place of the exact name, against deleting the sentence) lowers
  abstention 17.4 points, on PrimeKG and GloBI. Confidence filters, a
  larger model and an abstain instruction do not remove it. One sentence
  in the write-up: the partial bucket of my cell (some gold in context,
  answer right) has this shape, and their counterfactual is the clean way
  to show a partial context causes the answer rather than merely
  accompanies it.
- Beesetty 2026, Agreeing on the answer but not the reason (arXiv
  2611.13140). Failure categories assigned by ordered tests: 50.1% of
  failures carry evidence for more than one category, so the reported
  share of a category depends on the test order (swapping two tests moves
  the plurality in eleven of twelve models; the share of one category
  spans 26.4% to 76.4% over the six orderings), and native speakers agree
  with the classifier at kappa 0.93 on correctness and 0.09 on the
  category. Four checks before comparing failure-mode rates: report label
  co-occurrence, permute the tie-break, validate on a shared independent
  sample, audit the systematic disagreements. My failure typing
  (`src/memory/failures.py`) is exactly five ordered rules, and the Stage
  3 item reports the type shares and the type x recovering-arm chi-square
  without either of the first two checks. Added to that item: the
  co-occurrence of the rules per failure and the type shares under the
  other rule orders, before the 50-case audit is read, so that the
  "near miss wants the fused list, named or bridge miss wants dense"
  reading is shown to survive the order of the rules.
- Huang et al. 2026, Synapse-Control (arXiv 2611.13615). Advice from past
  runs selected by a control plane: rules shortlist candidates and a 1.7B
  classifier fine-tuned on teacher-labelled (state, suggestion) pairs
  scores whether a suggestion applies to the current state, in place of
  Sentry's generated failure diagnosis; a table of earlier guidance and
  its feedback puts a cooldown on repeats. AppWorld and WebShop, 1308
  attempts per method, 270 successes against the base's 208, half the
  control time of Sentry. This is the shared router over advice: one
  classifier for every lesson, learned offline from a teacher's labels,
  no per-lesson boundary and nothing revised from outcomes. Cite beside
  Sentry as the cheap-router baseline for applicability.

Seen and set aside: 2611.13144 SAT (skills admitted only after a measured
gain on matched development tasks; libraries swapped between two student
models, each does better with its own: a negative on transfer across
readers, cite if the write-up claims reader specificity), 2611.12988
Third Eye (persistent self-updates in 3-8B models lose their value after
the next update; argues for a no-update baseline and independent scoring),
2610.31303 (decision-theoretic account of memory value, LoCoMo and
LongMemEval), 2611.07342 (a router trained from repair outcomes decides
when an agent may retrieve; retrieval helps some cases and hurts others,
building automation), 2606.02357 (93-96% of tool-solved problems also
solved without the tool: the illusion-cell argument for tool traces),
2611.13254 (72% of failed agent runs already held evidence against the
error; in 88% of those no agent acted on it), 2611.13135 (which past
success is the reference for a failure, by action-sequence alignment),
2611.14149 (survey of information-seeking capabilities incl. retrieval
routing), 2605.25379 StateRAG (replacement; sufficiency field in an
explicit state), 2610.36991 SpectRAG (multi-hop context selection under a
token budget, MultiHopRAG), 2611.14019 PASE and 2611.14009 (skill and file
memory evolved by feedback; not on these sets).

## 2026-11-10

Listings read in full (cs.IR 56, cs.CL 364, cs.AI 887 entries, replacements
included; 1114 distinct ids); every abstract screened, the five below read
in full or as far as their results tables.

- Chu et al. 2026, Peer Memory (arXiv 2611.09990). Six agents on hotpot
  distractor questions, each holding one passage (two gold, four
  distractors), three rounds of "pick a peer, read its answer, revise"; the
  pick is a LinUCB contextual bandit over nine process features, rewarded
  by the F1 of the revised answer. The memory is the saved bandit state per
  (selector, peer) pair after a 40-question block, restarted on a second
  block cold, warm (saved state) or shuffled (the same state permuted
  across peer ids), all three still learning online. 80 hard questions, 12
  paired lineages, Qwen3-32B and Gemma-4-31B. Warm lowers hindsight regret
  against cold by 7.4% of cold regret on Qwen (CI -12.8 to -2.1, 10 of 12
  lineages) and 6.0% on Gemma; warm against shuffled is -7.4% on Qwen and
  -4.7 (CI -11.2 to +1.8) on Gemma; final F1 does not move (warm minus cold
  -1.26 points on Qwen, +0.23 on Gemma, intervals through zero). A second
  study reassigns the gold passages to other agents: warm is then 1.50 F1
  points below cold (CI -2.79 to -0.20) and the warm agents consult
  themselves 5 points more often. This is my shuffled-reveal control on a
  scalar-utility routing memory, on hotpot, in print, with my result's
  shape: the memory changes who is consulted, the regret moves, the task
  metric does not, and on one of two models the shuffled copy keeps most
  of the regret gain. Nothing is scoped or revised per lesson, so it is
  the scalar-utility baseline of Stage 5 and not the claim. Two things to
  take: regret as the primary endpoint with F1 beside it is my
  retrieval-level / EM split in their words, and the role-reassignment
  block is the drift test my stream still lacks (a memory that was right
  and goes stale), cheaper than switching dataset mid-stream. Cite beside
  Action Calibration as the second shuffled-memory control.
- Mitra 2026, Frozen-weight self-improvement (arXiv 2611.11342). A frozen
  Qwen3.5-9B agent; a larger writer turns its failure traces into "when
  situation then action" lessons in a propose / validate / keep-or-revert
  loop. The control that matters is a matched no-evidence search: the same
  writer, prompts, loop, selection and budget with the episodes replaced by
  a fixed sentence. On 2997 sealed tau2 retail decisions the standard
  harness scores 70.3%, the no-evidence search 76.8%, the trace lessons
  80.9%, so the registered contrast is +4.0 [+2.3, +5.7] (under their
  preregistered 5-point bar) and the search without any trace gets 60% of
  the gain, all of it on the task whose rule the writer's prompt already
  stated. Full conversations: 82.9% without the lessons, 81.6% with
  (-1.3 [-5.9, +3.3]). A registered gate admits a single lesson only on
  randomised on / off exposure with per-context non-inferiority and a harm
  bound: 2 of 12 tau2 lessons pass (none tested held out), 0 of 8 BFCL
  trace lessons, and the one BFCL lesson that passed did not replicate
  (-0.31 [-3.65, +3.12]); a neutral note with no procedure beats both
  lesson sets there (+4.5 [+0.7, +8.4]), and a blind audit finds 146 of
  240 held-out BFCL items defective. For me this is the Stage 6 result
  stated the way it should be: my "region is level with no memory and the
  show-all arms lose three points" has no matched no-evidence control (the
  same reflection and probation loop fed a fixed sentence instead of the
  episode) and no neutral-note arm, so I cannot yet say whether the
  reflection content did anything at all; both are cheap to add to the
  A5 table on the Mac. Their gate is a one-shot offline applicability
  screen (contexts fixed in advance, nothing revised after), i.e. Stage 4
  with a harm bound, not the online boundary; cite it as the strongest
  recent negative on failure-derived lessons transferring.
- Han et al. 2026, ChainCheck (arXiv 2611.11965). An audit of
  evidence-sufficiency scorers on musique, 2wiki and hotpot. Negatives are
  built by substituting the bridge entity in the later-hop passage (chain
  broken, text edited); the control cell substitutes it in both passages
  (chain intact, text edited); the contrasts are a chain effect, an edit
  effect and their difference, chain selectivity. Probes and readouts on a
  frozen Qwen3.8-27B, two LoRA variants, a zero-shot judge and four more
  judge models. On 324 musique test pairs nominal AUCs are 0.970-0.996
  while every trained system scores the intact-but-edited cell almost as
  a negative and has negative selectivity; only the zero-shot judge is
  chain-selective (+0.21 [0.13, 0.29]), and on 2276 hotpot pairs the
  musique / 2wiki pattern did not replicate (judge selectivity -0.007 to
  +0.042). On a crossed hotpot arm an artifact-only per-passage log-prob
  scorer that never reads the chain reaches AUC 0.997. The number for me
  is the surface gate: negatives made by removing all support are
  separable from positives by a surface classifier at AUC 0.959, against
  0.568 for the substitution negatives, so any learned "is the chain in
  context" verifier judged on removal negatives is a relevance detector.
  My gold-only / full-context arms are not edited text and the cell is
  read off gold labels, so Part A is not hit; but a learned sufficiency
  check, which the stop audit would want, needs their intact-chain edit
  cell as a control. Cite in the shortcut paragraph, with their list of
  disconnected-reasoning work.
- Pardawala et al. 2026, CoRA-Bench (arXiv 2611.10238). Context selectors
  (head / tail truncation, bm25, Qwen3 dense, dense plus reranker,
  LLMLingua-2, Provence) at shared 32K / 64K / 128K budgets on BABILong,
  LOONG, a NoLiMa diagnostic and LongMemEval, scored on evidence recall
  and on reader accuracy over the identical selected context (Gemini 2.5
  Flash-Lite, three seeds, paired bootstrap). At 32K the full context gets
  31.1% on BABILong against bm25 46.2% and Provence 48.1% (paired +15.1
  [10.9, 19.6] and +17.0 [12.5, 21.5]), 0.6% on NoLiMa against Provence
  27.4%, 63.2% on LongMemEval against dense 71.1%; LLMLingua-2 is below
  the full context everywhere (12.1% on BABILong). So on long haystacks a
  bm25 or Provence cut beats reading everything, and my C2 result (no cut
  short of the oracle above the full context, rerank3 below it) is a
  property of these pools: forty sentences, gold a sentence away from its
  distractors, every cut dropping a gold hop on about half the questions.
  The write-up has to say that and cite this beside the filter baselines
  of Stage 5c; Provence off the shelf, which that item lists, has its
  long-context numbers here already. Their reporting (recall and reader
  accuracy on the same selected context, paired) is the Stage 5c table.
- Kumar, Wu and Suley 2026, CARL (arXiv 2605.27788, v2 of today). PPO
  for tool use with the critic read at tool-call boundaries, Qwen2.5-3B
  and 7B. What I take is one table: a question is "within parametric
  competence" when the base model answers it in at least one of five
  no-tool rollouts, and with bm25 search that leaves 24% of hotpot, 43% of
  2wiki and 7% of musique questions parametric for Qwen2.5-7B-Instruct
  (16 / 32 / 4% at 3B). Those are a published yardstick for my parametric
  bucket under the same reader family: my closed-book EM on the
  confirmation folds is 0.173 / 0.214 / 0.032, in the same order and
  below theirs, as one greedy answer against the best of five should be.
  The one-of-five definition is cheap and I could report it beside the
  closed-book control. The rest (EM 47.9 / 48.3 / 30.4 against Search-R1
  42.8 / 41.7 / 22.1, a competence boundary at AUC 0.93) is not my object.

Seen and set aside: 2611.11840 (correct answers from certified
insufficient histories: executable logs where sufficiency is provable, a
reader gives concrete answers on 196 of 203 insufficient inputs and matches
the hidden reference on 87; the Part A cell in a domain with a proof, cite
if the draft needs one), 2605.15721 NCCE (instance-wise prompt routing by
collaborative filtering, hotpot 60.1%; routes prompts, offline),
2611.11509 SimplEvo and 2611.11560 LiveAsset (text lessons and intent
assets, frozen at test, applicability by judge), 2611.12109 SkillDuet
(skills turn detrimental as the model evolves; RL co-training),
2611.10170 EviCover (complementary-evidence recall up, correctness not),
2611.11396 (dense retrievers favour passages with answers the model
already knows), 2611.11771 ARMOR and 2611.11010 Lightfoot (RAG RL and
GraphRAG on the three sets, no numbers I need), 2611.10477 PatternBloom
(reasoning-pattern memory for agentic RAG, no datasets in the abstract),
2605.25379 StateRAG (typed retrieval state, +9.8 F1 musique), 2611.10542
BadEvolve (failure memory as a poisoning channel), 2611.11929 SoMem,
2611.12068 MIRIX-2.0, 2611.10683 TransMem, 2611.12872 HiVe-Mem
(conversational memory systems, no applicability model), 2606.03056
SkillDAG, 2606.04391 SkillAny, 2605.06978 GoSkills, 2611.10022 SkillCache,
2611.12041 SMO, 2604.20133 EvoAgent (skill libraries, no outcome-revised
scope), 2605.09252 When2Tool (tool necessity decodable from the prefill),
2611.10193 PISA and 2611.10848 MultiTurnRoute (model routers), 2611.11842
(shuffling an evidence graph does not hurt belief updating, robotics).

## 2026-11-09

Listings read in full (cs.IR 25, cs.CL 146, cs.AI 397 entries); every
abstract read, the four below read in full.

- Vahdat and Vaezipoor 2026, Decision Context (arXiv 2611.08644). A
  tool-using agent's corrections (from a user) and its self-assessed
  tool-call failures (retry-then-succeed, recurring errors, read off the
  traces) are compiled into imperative rule directives, each wired at
  compile time to a trigger node: the point in the trace before the failing
  call where the rule would have prevented it. At run time a rule is
  injected only where its trigger matches; rules are deduplicated and
  superseded by later corrections, and nothing about where a rule applies
  is revised from what happens after it fires. DC-Bench, 71 scenarios in 9
  behavioural dimensions, corrections seeded on one company and tested on
  another, an Opus 4.7 agent, a GPT-4 rubric judge, 5 runs. Mean compliance:
  no injection 10%, mem0 12%, zep 15%, AWM 34%, Memp 49%, naive RAG over
  traces 55%, annotated chunks 63%, typed graph 70%, the same graph plus
  self-assessment rules injected unconditionally 82%, triggered directives
  95%. That last step moves scope precision 78% -> 96% (8 scenarios) and
  conditional activation 84% -> 95% (12 scenarios) at 159 injected tokens
  per query against 1641; a variant that attaches a reason to each rule is
  flat or lower on every model they tried. The authors say the stages are
  cumulative (compilation, triggering and conflict handling are not
  separated) and that benchmark, baselines and rubrics are all theirs. For
  me this is the Stage 6 pair "every lesson shown every time" against
  "lessons shown where their region holds", in print for tool agents and
  with the region fixed at write time: 82 against 95, confounded as they
  say. Three things to take. Their no-regression check (wherever the
  no-injection agent passes, the memory must still pass) belongs in the A4
  table beside false application. Keep the reflection advice to a bare
  directive. And their scope-precision and conditional-activation scenarios
  are the question-pair analogue of my twins. What they do not do is the
  claim under test: no trigger is narrowed, split or retired from later
  outcomes, and there is no shuffled-content control; the show-all baseline
  now has a published number.
- Schmid et al. 2026, FondueQA (arXiv 2611.09274). A multi-hop benchmark
  built so that every required fact lives in exactly one gold document and
  nowhere else in the question or the other documents (198,375 candidates,
  31,077 validated, 13,063 released; Wikipedia of October 2017), so
  removing a document removes one fact. Conditions: all gold, no gold,
  question only, bridge-only against target-only (the answer-bearing
  document), leave-one-out, and competitor distractors at fixed context
  size. Thirteen model configurations, Qwen3-8B among them. On FondueQA the
  bridge document matters more than the answer-bearing one for most
  models, more so for small ones; competitors that support a wrong answer
  cut EM by up to about 15 points and competitors that support the right
  one add more than 25. The same fact-isolation checks keep 3,424 of 7,404
  HotpotQA (46.2%), 7,740 of 12,576 2Wiki (61.5%) and 531 of 2,417 MuSiQue
  (22.0%) instances, and on those subsets (HotpotQA-Ext, 2Wiki-Ext) the
  role effect reverses: target-only beats bridge-only for most models,
  which matching entity popularity and restricting to easy questions do
  not remove (the popularity matching is run on 2Wiki-Ext). Two things for
  me. Their HotpotQA and 2Wiki result is my intervention arm (the reader
  does as well with the answer-bearing gold alone as with all of it) from an
  independent harness, and their FondueQA reversal says it is a property of
  how the sets were built, not of readers; cite beside Sufficient Context
  and the Stage 5c paragraph. And their retention rates are a caveat on
  the gold-completeness partition: on the standard sets a fact can be
  supported outside its gold paragraph (680 HotpotQA and 566 MuSiQue
  instances fail role isolation alone), so part of my "correct without
  gold" cell is a second source in the pool rather than parametric recall;
  report the share that passes a fact-isolation check, or cite theirs. The
  competitor result also names a distractor the reader-context arms did not
  try: a same-type candidate for the missing hop.
- Luo, Wen and Wang 2026, Agentic Abstention (arXiv 2606.28733, v3 of 6
  Nov). Abstention as a sequential decision (answer, abstain, or act again)
  over 28,000 instructions from WebShop, Terminal-Bench 2.0 and
  AbstentionBench QA sets; timely recall is abstaining at the first step
  where it is warranted. Thirteen systems, the best at 32.6% timely and
  84.2% overall. CONVOLVE is an ACE-style playbook: a reflection model reads
  each rollout for the observation that made stopping warranted, a curator
  writes stopping rules into fixed sections, the playbook goes into the
  system prompt. Built from 20 trajectories (8 more for validation),
  evaluated on 101 held-out abstention-only WebShop tasks: Llama-3.3-70B
  timely recall 26.7 -> 57.4, overall 83.2 -> 100.0; Llama-3-8B 6.9 -> 12.9
  with the 70B playbook. The row that matters is in their Table 2: the same
  model with in-context examples instead gets 55.4 and 97.0, so the
  distilled rules add two points over showing episodes (how many examples
  the ICL row uses is not stated). Never scoped, never revised. For me: the
  stop decision is learnable from a handful of episodes (the stop audit),
  and raw episodes in context is a control the Stage 6 table lacks; add it
  beside the flat and show-all lessons, since a lesson memory that does not
  beat its own source episodes is compression, not learning. One model
  family, n=101, WebShop only.
- Yang et al. 2026, ENGRAM (arXiv 2611.09472). Experience records are typed
  by skill; a skill enters LoRA training once mastered or demonstrated
  often enough, and its records leave retrieval only after a verification
  gate compares the updated model without retrieval against the base model
  with retrieval on reserved probes. Qwen3-8B, 3.1-8.4 points over
  frozen-weight retrieval on six benchmarks. The piece for me is the
  HotpotQA release study: 600 records, 3 of 5 skills pass, 331 archived;
  held out, retain-all EM/F1 54.4/71.1, immediate release (13 records left)
  50.9/66.8, random release at the same 269 retrievable records 51.6/67.6,
  verified release 54.0/70.9. Not my object (the lessons go into weights),
  but the budget-matched random-release row is the control my retire
  operator lacks: retiring the lessons the operator picks has to beat
  retiring the same number at random. Add it to the operator ablation if
  the operators run again.

Seen and set aside: 2611.09792 (randomised in-trajectory interventions for
causal effects on agent outcomes; the balanced-exposure design already noted
from 2610.02070), 2611.09028 Scout (routing from a frozen small model's
prefill activations, features that are not process statistics, for model
routing), 2604.23853 ClawTrace (skill patches by rule type: prune patches
are guardrails, preserve patches regress), 2611.09457 (knn over neighbour
labels recovers most of a retrieval-augmented annotation gain; the surface
key again), 2611.09609 (the wrong-user control is confounded by topic),
2611.08855 (a source's reliability transfers within a scope, in model
beliefs), 2611.09807 (compaction against retrieval memory on LoCoMo, McNemar
on the disagreeing questions), 2602.02865 MemSkill (evolving memory
routines, HotpotQA among the sets), 2611.09348 (poisoned reference answers
become trigger-conditioned rules in a skill optimiser), 2611.09084 ACTOR
(queried labels usable only for later samples, the decide-then-reveal
protocol in test-time adaptation), 2611.08498 (graph-first, dense-fallback
multi-hop RAG, no numbers in the abstract), 2605.13481 (GraphRAG on
hotpot / 2wiki / musique, judge gains), 2611.09554 (lost-in-the-middle by
positional modulation), 2611.09721 MemoryDojo (poisoning through agent
memory).

## 2026-10-05

Listings read in full (cs.IR 17, cs.CL 185, cs.AI 402 entries); about
thirty abstract pages checked, the closest read in full.

- Ji, Lu, Zhang and Olukotun 2026, Sentry (arXiv 2610.02994). Failure
  lessons are conditional knowledge: kept in the agent's context they
  misfire where their failure is absent (a frozen playbook as background
  context lowers WebShop reward 0.364 -> 0.296 and Mind2Web Replay 0.651 ->
  0.599), so the playbook stays outside the context and a lesson is exposed
  only when a rule-based detector over the last five reason-act-observe
  cycles sees a failure of its type (progress: repetition, stall;
  reasoning / grounding: unsupported claim, action-reasoning mismatch).
  Retrieval is a predicate, not an embedding: same failure type, at least
  one shared retrieval label, ranked by label overlap, k=5, falling back to
  the most recent entries of the type. A lesson (type, labels, trigger
  pattern, repair principle) is written only after a recovery judged from
  the next ten cycles without task reward; nothing is revised, narrowed or
  retired after admission. WebShop, AppWorld, SWE-bench Lite, Mind2Web
  Replay, online from scratch; +37% over the best runtime-intervention
  baseline, +39% over ACE where both run. This is the typed-trigger half of
  my failure memory (Stage 3) with the condition "the failure is present
  now" fixed in advance and never learned; the control they run (the whole
  playbook always visible) is the unconditioned baseline I should also
  have: every lesson exposed to a shared router, no per-lesson region. The
  gap they leave is the one under test here, whether the region a lesson
  applies in can be revised from later outcomes; cite as the strongest case
  that exposure conditions matter at all.
- Liu et al. 2026, Action Calibration (arXiv 2610.02769). Within one task,
  agents gain from interaction history even when the past actions are
  shuffled, and breaking the action-observation correspondence costs
  little, so the history is used as context and not as experience.
  Labelling each observation as the outcome of its action helps on its
  own; a learned calibrator then reassesses past actions and records only
  some of them. The point for me is the selective write: an experience
  that is kept is a decision, and a memory evaluation needs the
  shuffled-history control (does the policy use which past outcome went
  with which situation, or only that there were past outcomes). On the
  stream that is a permutation of the revealed outcomes across questions
  before they enter a lesson; a policy that does as well on shuffled
  reveals is not learning applicability. Add it as a control row.

Seen and set aside: 2610.02687 GraphMemory (strategies as a graph,
subgraph retrieved per query, token cost is the claim), 2610.02945
(Continual Graph Memory for a maths agent: negative findings recalled with
a scope, no learning of the scope), 2610.02932 PACE (when to compile a
repeated GUI procedure into a program, an online payback rule), 2610.02361
SEDIMA (insight memory across evolutionary-search runs), 2610.03190 Nautil
(when the evidence suffices to close a case, with an evidence-removal
control), 2610.03020 DyadMem, 2609.38021 (an audit of a long-term-memory
evaluation: reader variation and gains concentrated where the baseline
lacked evidence; no untouched holdout), 2610.02070 Causal Memory Policy
(already in the 2 Oct entry; cross-listed again).

## 2026-10-02

Listings read in full (cs.IR 24, cs.CL 280, cs.AI 568 entries); twenty
abstract pages checked, the two closest read in full.

- Li 2026, CAVE-Mem (arXiv 2610.00238). A past search lesson is stored as a
  typed operator with three hand-written predicates (memory substrate,
  answer contract, failure boundary) and a cached utility; the operator may
  change a base memory-search answer only if every predicate matches and its
  utility, cross-fitted from diagnostic blocks that exclude the target
  block, is positive, otherwise the system abstains. Training-free, nothing
  revised after construction, no revision log. Baselines R2Mem
  (relevance-only reuse), Mem0, A-Mem, MemoryOS, LightMem, Memory-R1, GAM
  and plain RAG; LoCoMo +6.5 F1 over R2Mem with GPT-4o-mini, HotpotQA
  128-question subsets +3.5 F1 at 56K context and about zero at 224K and
  448K, NarrativeQA +2.1; operators fire on 2-16% of questions. This is my
  Stage 4 static-conditions baseline in print, with a utility veto and
  abstention added, so Stage 4 gets both. Copy the cross-fitting: any
  per-lesson utility I report is estimated from blocks that exclude the
  question being scored.
- Behnam and Wang 2026, Causal Memory Policy (arXiv 2610.02070). A memory
  that is never retrieved has no identified utility, however the store is
  ablated; they reserve k of B=6 context slots for memories exposed with
  known, balanced propensities and estimate per-memory utility by
  self-normalised IPW, with a forget rule scaled by an irreversibility
  ratio. On LongMemEval and LoCoMo 54% and 67% of required memories are
  unidentified without the intervention; required-vs-not AUC 0.54
  (store-level ablation) to 0.66 (exposure); per-query utility reaches
  0.78 AUC on the query it was estimated for, and no query-independent
  aggregate (mean 0.55 AUC, max, recency) correlates above r=0.10 with
  contribution on unseen queries. Two things for me. The scalar per-memory
  utility baseline is shown to be the wrong object even when identified,
  which is the argument for conditions over features rather than a number
  per lesson; cite in the motivation. And the positivity point is why the
  retrieval-level outcome matters here: every arm is run on every
  question, so the counterfactual for a lesson that did not fire is
  observed, not estimated. Say that in the write-up, and use their
  balanced-exposure design if Stage 6 probing happens.
- Zhang 2026, What Does a Skill Actually Do? (arXiv 2609.33153). Critical
  review of 135 papers' tool and skill evaluation designs by treatment
  contrast, population, outcome, budget and identification assumption. The
  point that bites: pairing with/without runs on the same task does not
  identify the invocation effect when the comparison conditions on the
  treated run having triggered, and paired gain/regression counts measure
  discordance, not the share of tasks made worse. My false-application and
  repeated-failure rates condition on the lesson firing. Report them, but
  also the unconditioned contrast on the full stream at matched retrieval
  cost (the no-memory-relative gain of TIDE), and use the checklist.

Seen and set aside: 2610.01787 (lessons, locators, procedures and state
facts routed to weights or context by two properties fixed in advance),
2605.08386 SkillLens v2 (accept / decompose / rewrite / skip per skill
unit), 2610.00366 (memory evaluations should hold history access fixed and
report retention and selection apart), 2605.28009 MemGuard (typed memories
so that episodes do not become rules), 2610.00094 (finite-sample
certificate that a learned memory decision beats an incumbent), 2610.01161
FAULT (per-error-type costs updated online), 2609.39022 (verification
failures to reusable guidance, no conditions), 2610.01767 MatRAG
(hierarchical multi-hop retriever, retrieval quality only).

## 2026-10-01

Listings read in full (cs.IR 41, cs.CL 269, cs.AI 613 entries); the
September ids below were checked against their abstract pages and the three
closest read in full.

- Pu, Tang and Zhang 2026, CounterMem (arXiv 2609.31874). After a failed
  action the agent tests local alternatives against an executable checker
  (tests, proof checkers, solvers); verified fixes are stored as {situation,
  bad action, better action, evidence, condition, reuse statistic}. The
  condition is a free-text field matched by similarity plus a compatibility
  rule, the reuse statistic is an EMA frozen after construction, and a DQN
  over per-record statistics decides whether to use a record; nothing is
  revised at evaluation time. Baselines ExpeL, Voyager, MemGPT, ReasoningBank
  and a compute-matched best-of-N; proof, repair and SQL tasks, no retrieval.
  The nearest per-lesson condition on this scan, and it is my
  static-conditions + shared-router pair. Cite.
- Guo 2026, SkillApt (arXiv 2609.26863). Load/abstain for retrieved skills:
  k=5 nearest past states by hashed bag of words, vote over paired
  with/without outcomes, fixed threshold, offline. Similarity memory with
  counterfactual labels, no condition stored. The with/without pairing is the
  right way to label a lesson; gold per-hop hit/miss is the analogue here.
- Cheng et al. 2026, Scope Before You Persist (arXiv 2609.29144). Two
  decisions for a persistent skill edit: is it supported (a conjunction of
  one-sided paired-bootstrap bounds over three test channels) and where does
  it apply (one of nine code-repair families, given with the task, never
  learned, never revised). Scoped retrieval raises hidden-test utility and
  removes harmful deployments against seven baselines. The cleanest
  statement of the motivating claim, with a fixed label as the scope; cite,
  and keep the conjunction-of-lower-bounds acceptance rule in mind for the
  operators.
- Liang et al. 2026, UpliftMem (arXiv 2609.36805). Memory retrieval trained
  on set-level execution uplift over the same executor without memory, probe
  rollouts picked by a value-of-information criterion; scorer frozen at test,
  no conditions stored. Already does the Stage 6 probing item as VOI over a
  set utility; if that item stays, frame it as VOI over per-lesson
  boundaries.
- Bacellar 2026, Per-Query Gating of LLM Rerankers (arXiv 2609.22880). A
  per-(dataset, k) classifier over 27 pre-call features (score statistics of
  two retrieval lists, their agreement at several depths, query shape, an
  optional query-embedding PCA) decides whether to run the reranker, trained
  once per fold and frozen; evaluated on last-hop@k with one gold target
  passage per question on 2wiki, musique and hotpot under a pre-registered
  non-inferiority rule, against a score-gap gate, the best fixed action, a
  random gate at matched skip rate and the oracle. My shared router in
  published form, offline, with a single-target label; per-query-type gating
  is named as untested. Reuse the feature list and the non-inferiority
  framing; mine is online, per lesson and scored on full per-hop gold.
- Bacellar 2026, Predictable Failure in Multi-Hop Retrieval (arXiv
  2609.22056). Logistic confidence score over query-time score-distribution
  features gives calibrated abstention on musique, 2wiki and hover. The
  premise that process features predict hit/miss, with a feature set; cite.
- Li, Zhang and Ming 2026, Beyond the Query (arXiv 2609.12437). Matched
  query-only vs query-plus-retrieval-signal run/skip routers for adaptive
  multimodal RAG: the retrieval-state features do not beat the query-only
  control. Plan change: every Stage 5 comparison needs a matched query-only
  router on the query-stage features alone.
- Mondal et al. 2026, Before Answering (arXiv 2609.32269). A classifier that
  only counts paragraphs reaches 0.98 AUROC on musique evidence sufficiency,
  so they build a size-matched set before training the estimator (MemSafe).
  Plan change: any applicability or sufficiency model here gets a
  size-matched check (hop count, pool size and n_hits are trivial predictors).
- Anand et al. 2026, DRAG (arXiv 2609.17709). Per-query retriever and
  generator configuration selection from query-performance-prediction
  signals or a fine-tuned router, offline. Cite only.
- Sato et al. 2026, Evidence Sufficiency Boundaries (arXiv 2609.01687).
  Trains a small model to abstain under partial evidence and answer once the
  ordered chain is sufficient. Same object as the gold-completeness
  partition; cite next to Sufficient Context, I measure rather than train.
- Tian, Ganguly and Macdonald 2026 (arXiv 2609.16453). Partial answers after
  each agentic-RAG iteration plateau before natural termination; predicted
  utility drives early stopping. Prediction-side complement to the stop
  audit and HALT.
- Ye et al. 2026, CoEvo-Mem (arXiv 2608.01739). A residual router corrected
  online from task outcomes plus per-memory values updated from trajectory
  feedback, alternating updates: my shared online router and scalar utility
  baselines in one loop, no per-memory condition, no revision log. The
  strongest combined baseline. Also Iscan 2026 (arXiv 2604.27283, contextual
  bandit with abstention over a 16-feature retrieval-evidence state, updated
  after every decision, but evaluated on synthetic artefacts only) and Wu et
  al. 2026, U-Mem (arXiv 2602.22406, Thompson sampling over memory utility,
  +14.6 on HotpotQA over memory baselines): scalar utility with online
  feedback, published.
- Pu 2026, BeliefRAG (arXiv 2609.39139). Adaptive-RAG controller with an
  explicit per-episode belief state (sufficiency, reliability, conflict,
  uncertainty, gap, cost) from one verifier call and calibrated retrieval
  scores; only an answerability calibrator and a state-flip predictor are
  fitted. Hotpot, 2wiki, musique and three single-hop sets at n=100 each.
  Within-episode only, no cross-question memory, so the gap stays open; cite
  as the controller baseline. Two results to reuse: calibrated answerability
  dominates the other belief dimensions, and the same calibrator falls from
  0.78 to 0.65 AUC under source shift, which is the case for revising
  conditions online rather than fitting them once.
- Piao, Wang and Chen 2026, Do Self-Evolving Skills Generalize to Held-Out
  Tasks? (arXiv 2609.39148). Six skill-learning methods on six benchmarks
  with a fixed split: of 21 skills that improve on train, 5 keep the gain on
  test, 13 part of it, 3 none; the failures are rules written for one task
  and skills that never say when they apply. A no-persistence control
  (regenerate a skill per task from a meta-skill) wins all six. The cleanest
  external evidence that persisted lessons without an applicability boundary
  over-generalise; cite in the motivation, and add the no-persistence
  control to the Stage 5 baselines.
- Meng et al. 2026, U-Fuzz (arXiv 2609.38275). Memory-use failures as
  fuzzing: mutate the query or the memory state under stated obligations,
  validate the mutant, steer the next mutation by observed memory behaviour;
  finds "correct memory used wrongly" cases from final answers alone. A
  ready-made way to construct the contradicting probes the boundary tests
  need; cite in the evaluation and consider its mutation-obligation framing
  for the twins.
- Mao et al. 2026, TIDE (arXiv 2609.37544). Memory evolution from delayed,
  confounded feedback: responsibility credit spreads an outcome over the
  memories used, memories are reinforced, crossed, mutated or evicted, and
  memory evolution gain is utility over a no-memory baseline on strictly
  future tasks. Credit assignment to the lessons applied is the same problem
  here, and the prospective no-memory-relative metric is the one to report.
- Not entries, noted: 2607.05712 Scoring a Set (set-level evidence scorer,
  a candidate arm), 2609.39075 RAGScope (leakage-controlled gate evaluation,
  calibration collapses leave-source-out), 2609.39957 HiSentinel and
  2609.38822 SkillSeek (hindsight-trained gates, offline), 2609.38353
  TAGGraph (bm25 beats graph retrieval over agent histories), 2609.39578
  Box2-Bench (selective reliance on fallible guidance), 2609.11060 (memory
  curator with scope checks, scopes are text), 2609.32511 ShareMem,
  2609.32521 MemAgent, 2609.35808 MATE, 2609.32313 MemTransfer.

## 2026-09-30

- Tao et al. 2026, RealHop (arXiv 2609.36984). Behavioral necessity rate by
  dropping declared evidence. Same probe as the drop-one arm here; cite as the
  closest contemporary and keep my partition as the addition.
- Mo et al. 2026, EMNLP (arXiv 2609.17043). Per-hop retrieval-vs-extraction
  failure decomposition on MuSiQue/HotpotQA/2Wiki. Overlaps the stop audit;
  differentiate by the closed-book control and the paired config comparison.
- Roh and Han 2026, HALT (arXiv 2608.02009). Qwen2.5-7B on my three datasets:
  the loop stops before gold coverage on 51-79% of questions; forcing
  continuation raises EM on the under-covered subset. The forced-continuation
  run in Phase 2 replicates this with the correct-but-premature cell added.
- Asad et al. 2026, Faithfulness Is Not Free (arXiv 2608.30996). INT4 KV cache
  on Qwen2.5-7B/HotpotQA degrades judged faithfulness while accuracy holds.
  Phase 4 extends with gold grounding and weight quantization on-device.
- Ke et al. 2026 (MDPI AI 7(8):320). Answer quality x supporting-fact recovery
  on full HotpotQA dev with Qwen3-8B, BM25/BGE/hybrid, partial-fact buckets.
  The nearest 2x2; mine adds the closed-book split, the ordered partition, the
  shortcut bucket and paired tests across configs.
- Jain and Vedam 2026, CUE-R (arXiv 2604.05467). Remove gold supports on
  HotpotQA/2Wiki with Qwen3-8B; about half of correct answers survive.
- Bala 2026 (arXiv 2607.00725). Coverage rises while F1 stays flat on the same
  datasets and reader family. Same decoupling observation; cite.
- ONCU 2026 (arXiv 2606.06758). Matched no-evidence / retrieved / oracle
  conditions on HotpotQA and 2Wiki with open models. The intervention-arm
  template.
- Joren et al. 2025, ICLR, Sufficient Context (arXiv 2411.06037). Stratifies
  HotpotQA and MuSiQue by context sufficiency; models are right 35-62% of the
  time with insufficient context; Table 2 lists the causes I now measure per
  question. The paper a reviewer will name first.
- Chen et al. 2026, WWW, TRACE (arXiv 2602.21230). Source of the phrase
  "high-score illusion" for deep-research agents; credit and disambiguate.
- Jiang et al. 2025, ISCA, RAGO (arXiv 2503.14649). Iterative retrieval with
  per-hop prefill; TTFT and TPOT reported separately. The accounting to copy.
- 2609.37226 Follow the Entities (entity-resolved navigation for agentic
  search); 2609.37469 Relevance Is Not Sufficient Evidence; 2609.35774
  post-generation verification beats retrieval tweaks on long documents;
  2609.35782 evidence crowding under fixed context slots; 2609.35773
  Socrates-RAG. None report a query-free structural control or the
  gold-completeness cell with a closed-book split.
- Entity/passage-graph retrievers now crowded: ConRAG 2609.35193, NexusRAG
  2609.37661, STITCH-RAG 2609.34127, SentGraph 2601.03014, PAGE-RAG
  2608.29753, BDTR 2509.25530, LiteRAG 2609.10239. Set-wise / learned
  selectors: SETR 2507.06838, DPS 2508.09497, AdaGATE 2605.05245. The graph
  arm here is a re-implementation of HGN/DFGN-style title links with the
  artifact control as the point, not a new retriever.

## Older, to cite

Min et al. 2019 (single-hop reader reaches 67 F1 on HotpotQA); Chen and
Durrett 2019 (sentence-factored models solve more than half); Jiang and Bansal
2019 (adversarial distractors break word-matching shortcuts); Trivedi et al.
2020, DiRe (drop-one probe; only 18 of 72 F1 points from connected reasoning);
Trivedi et al. 2022, MuSiQue (HotpotQA > 2Wiki > MuSiQue in disconnected
reasoning); Petroni et al. 2021, KILT-EM (EM only with gold provenance);
Hofstaetter et al. 2022, FiD-Light (passage-correct x text-correct on a latency
frontier); Longpre et al. 2021 (memorisation ratio grows with size); Stolfo
2024 (retrieved- vs pretraining-grounded correct outputs across sizes); Qi et
al. 2019, GoldEn (per-hop recall); Xiong et al. 2021, MDR; Zhu et al. 2025,
ChainRAG; Kaushik and Lipton 2018 (input-ablated baselines); Card et al. 2020
(power analysis for NLP comparisons).
