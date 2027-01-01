#!/usr/bin/env bash
# Everything the committed results come from, stage by stage, from a fresh clone.
#
#   scripts/run_all.sh                    every stage (the model stages need the Mac)
#   scripts/run_all.sh --no-model         only the stages that need no generation
#   scripts/run_all.sh --model-only       only the generation stages
#   scripts/run_all.sh --only analyses,plots
#   scripts/run_all.sh --smoke [...]      a few questions per stage, written to a
#                                         scratch results dir, never to results/
#   scripts/run_all.sh --dry-run [...]    print each python step (stage, kind, command),
#                                         run nothing
#   scripts/run_all.sh --record FILE [...] run, and append to FILE every file each
#                                         python step wrote (scripts/manifest.py reads it)
#
# Stages, in order. [model] stages generate with the local model (MLX, Metal)
# and write results/<run>_{qa.csv,trace.jsonl,per_hop.json,2x2.png,...}; the
# others only read data/processed and committed results/ files.
#
#   data           downloads, processed jsonl, folds                     no model
#   retrieval      retrieval-only evals (bm25, dense, hybrid)             no model
#   qa             Part A: retrieval + answer runs by config and fold     [model]
#   interventions  Part A: gold / answer-only / bridge-only / distractor  [model]
#   reader_ctx     Stage 5c: what the reader is handed                    [model]
#   agents         Stage 6 and 6b: the agents, the memory gates, rounds   [model]
#   analyses       decomposition, criteria, stop audit, prereg, agent     no model
#                  losses and traces; rewrites the committed tables in place
#   memory         Stage 1b-5: experience logs rebuilt from the committed no model
#                  traces (src.memory.backfill), then the memory tables
#   plots          2x2 and per-hop plots redrawn from committed files     no model
#
# 2wiki needs data_ids_april7.zip unpacked into data/raw/2wiki/ by hand; every
# 2wiki step is skipped when data/processed/2wiki_dev.jsonl is missing.
#
# After a full --no-model pass, `git status --short results/` lists the tables
# that did not come out byte-identical (expected: none but the plots, whose
# bytes depend on the matplotlib build).
set -euo pipefail
cd "$(dirname "$0")/.."

SMOKE=0
DRY=0
RECORD=""
WANT_MODEL=1
WANT_CPU=1
ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=1 ;;
    --no-model) WANT_MODEL=0 ;;
    --model-only) WANT_CPU=0 ;;
    --only) ONLY="$2"; shift ;;
    --dry-run) DRY=1 ;;
    --record) RECORD="$2"; shift ;;
    -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

PYBIN=${PY:-python}
CUR_STAGE=""; CUR_KIND=""
# Every python step goes through py(). --dry-run prints it; --record runs it and
# appends one line per file it wrote under results/ (or the smoke copy), data/
# processed or the folds: stage, kind, the command, the file (tab-separated).
py() {
  if [ "$DRY" = 1 ]; then
    printf '%s\t%s\t%s\t-\n' "$CUR_STAGE" "$CUR_KIND" "python $*"; return 0
  fi
  if [ -z "$RECORD" ]; then "$PYBIN" "$@"; return; fi
  local stamp; stamp=$(mktemp "${TMPDIR:-/tmp}/run_all_stamp.XXXXXX")
  sleep 1   # mtime granularity
  "$PYBIN" "$@"
  local f rel
  while IFS= read -r f; do
    rel=${f#"$RES"/}; [ "$rel" != "$f" ] && f="results/$rel"
    printf '%s\t%s\t%s\t%s\n' "$CUR_STAGE" "$CUR_KIND" "python $*" "$f" >> "$RECORD"
  done < <(find "$RES" data/processed -type f -newer "$stamp" ! -name 'smoke_*' 2>/dev/null | sort)
  rm -f "$stamp"
}
PY=py
export PYTHONPATH=.${PYTHONPATH:+:$PYTHONPATH}   # scripts/*.py import src
SMOKE_N=${SMOKE_N:-5}
RES=results
if [ "$SMOKE" = 1 ] && [ "$DRY" = 0 ]; then
  RES=$(mktemp -d "${TMPDIR:-/tmp}/run_all_smoke.XXXXXX")
  # analyses read and write the same dir: give them a copy, never the originals
  cp -R results/. "$RES/"
  echo "smoke: results go to $RES"
fi
HAVE_2WIKI=0
[ -f data/processed/2wiki_dev.jsonl ] && HAVE_2WIKI=1
[ "$DRY" = 1 ] && HAVE_2WIKI=1   # list the 2wiki steps too
ON_MAC=0
[ "$(uname)" = Darwin ] && ON_MAC=1
[ "$DRY" = 1 ] && ON_MAC=1       # and the Mac-only memory steps
HOTPOT=data/processed/hotpotqa_dev.jsonl
HOTPOT_TRAIN=data/processed/hotpotqa_train.jsonl
MUSIQUE=data/processed/musique_dev.jsonl
WIKI=data/processed/2wiki_dev.jsonl
F=results/folds

stage() {  # stage NAME KIND(model|cpu): should this stage run?
  local name=$1 kind=$2
  if [ -n "$ONLY" ] && [[ ",$ONLY," != *",$name,"* ]]; then return 1; fi
  if [ "$kind" = model ] && [ "$WANT_MODEL" = 0 ]; then return 1; fi
  if [ "$kind" = cpu ] && [ "$WANT_CPU" = 0 ]; then return 1; fi
  CUR_STAGE=$name; CUR_KIND=$kind
  [ "$DRY" = 1 ] && return 0
  echo; echo "=== $name ($kind)"
}

# cfg NAME: the config path to run with. Under --smoke, a copy whose
# paths.results_dir is the scratch dir, so nothing is written to results/.
cfg() {
  if [ "$SMOKE" = 1 ]; then
    local tmp="$RES/smoke_cfg_$1.yaml"
    { cat "configs/$1.yaml"; printf '\npaths:\n  data_dir: data/processed\n  index_dir: data/processed/index\n  results_dir: %s\n' "$RES"; } > "$tmp"
    echo "$tmp"
  else
    echo "configs/$1.yaml"
  fi
}
NSMOKE=(); [ "$SMOKE" = 1 ] && NSMOKE=(--n "$SMOKE_N")
# ids FOLD: the fold file (under --smoke, its first SMOKE_N ids)
ids() {
  if [ "$SMOKE" = 1 ]; then
    head -n "$SMOKE_N" "$F/$1.txt" > "$RES/smoke_ids_$1.txt"; echo "$RES/smoke_ids_$1.txt"
  else
    echo "$F/$1.txt"
  fi
}

# qa CONFIG FOLD NAME [SPLIT]: one answer run on a committed fold
# (under --smoke the first SMOKE_N ids of it).
qa() {
  local extra=()
  [ -n "${4:-}" ] && extra+=(--split "$4")
  $PY -m src.eval.run_qa --config "$(cfg $1)" --ids "$(ids $2)" --name "$3" ${extra[@]+"${extra[@]}"}
}

losses() { $PY -m src.eval.agent_losses --results "$RES" "$@"; }

# ---------------------------------------------------------------- data
if stage data cpu; then
  $PY -m data.download --datasets hotpotqa hotpotqa_train musique
  $PY -m data.prepare_hotpotqa
  $PY -m data.prepare_hotpotqa --split train      # train_hard and the memory's train fold
  $PY -m data.prepare_musique
  if [ "$HAVE_2WIKI" = 1 ] || [ -d data/raw/2wiki ]; then
    $PY -m data.prepare_2wiki; HAVE_2WIKI=1
  else
    echo "2wiki: no data/raw/2wiki, skipped"
  fi
  # the folds are committed; these rewrite them and must leave results/folds unchanged
  $PY -m data.folds
  $PY -m data.folds --train-mem
  $PY -m data.folds --train-hard
  $PY -m data.folds --confirm2
  $PY -m data.folds --confirm3
  $PY -m data.folds --musique-confirm2
  [ "$DRY" = 1 ] || git diff --exit-code --stat -- results/folds || { echo "folds differ from the committed ones" >&2; exit 1; }
fi

# ---------------------------------------------------------------- retrieval
if stage retrieval cpu; then
  # the committed per-question tables (results/bm25_<ds>_dev_retrieval.csv)
  for c in bm25 bm25_musique; do
    $PY -m src.eval.run_retrieval --config "$(cfg $c)" ${NSMOKE[@]+"${NSMOKE[@]}"}
  done
  [ "$HAVE_2WIKI" = 1 ] && $PY -m src.eval.run_retrieval --config "$(cfg bm25_2wiki)" ${NSMOKE[@]+"${NSMOKE[@]}"}
  # configs/{dense,hybrid}_*_retrieval.yaml and dense_bge.yaml run the same way;
  # their tables are not committed
  # N3 (12 Dec): one corpus of every hotpot dev question's paragraphs, and how
  # often one search with the question finds the gold there against the pool.
  # The bge embeddings of the corpus are made once beside it (about 11 minutes
  # a form on 6 threads; 40 minutes for both on 4 busy ones), so --smoke skips it.
  $PY -m data.corpus --data $HOTPOT --out data/processed/corpus_hotpotqa_dev.jsonl
  if [ "$SMOKE" = 1 ]; then
    echo "corpus recall: embeds the whole corpus, skipped under --smoke"
  else
    $PY -m src.eval.corpus_recall --results "$RES" --ids "$F/hotpot_explore.txt" --out corpus_recall_hotpot_explore
  fi
fi

# ---------------------------------------------------------------- qa [model]
# Exploration runs keep their first names (*_dev: dev positions 0-499, the
# same ids in the same order as the explore fold); confirmation runs read the
# confirm folds, written before they ran (docs/preregistration.md).
if stage qa model; then
  $PY scripts/check_env.py
  for fold in explore confirm; do
    sfx=$([ $fold = explore ] && echo dev || echo confirm)
    qa closed_book      hotpot_$fold closed_book_hotpot_$sfx
    qa bm25             hotpot_$fold bm25_hotpot_$sfx
    qa bm25_k13         hotpot_$fold bm25_k13_hotpot_$sfx
    qa hybrid           hotpot_$fold hybrid_ircot_hotpot_$sfx
    qa rerank_bge       hotpot_$fold hybrid_ircot_rerank_hotpot_$sfx
    qa hybrid_ircot_k20 hotpot_$fold hybrid_ircot_k20_hotpot_$sfx
    qa closed_book_musique musique_$fold closed_book_musique_$sfx
    qa bm25_musique        musique_$fold bm25_musique_$sfx
  done
  qa bm25_k7_musique     musique_confirm bm25_k7_musique_confirm
  qa hybrid_musique      musique_confirm hybrid_musique_confirm
  qa hybrid_ircot_musique musique_confirm hybrid_ircot_musique_confirm
  if [ "$HAVE_2WIKI" = 1 ]; then
    for fold in explore confirm; do
      sfx=$([ $fold = explore ] && echo dev || echo confirm)
      qa closed_book_2wiki 2wiki_$fold closed_book_2wiki_$sfx
      qa bm25_2wiki        2wiki_$fold bm25_2wiki_$sfx
    done
    qa bm25_k13_2wiki 2wiki_confirm bm25_k13_2wiki_confirm
  fi
  # experience logs with the shadow arms (Stage 1b), dev positions 0-1499
  # (the musique one is the whole answerable dev set)
  for ds in hotpot musique; do
    n=(); [ "$SMOKE" = 1 ] && n=(--n "$SMOKE_N") || { [ $ds = hotpot ] && n=(--n 1500); }
    $PY -m src.eval.run_qa --config "$(cfg bm25_arms_$ds)" ${n[@]+"${n[@]}"}
  done
  [ "$HAVE_2WIKI" = 1 ] && $PY -m src.eval.run_qa --config "$(cfg bm25_arms_2wiki)" --n "$([ $SMOKE = 1 ] && echo $SMOKE_N || echo 1500)"
fi

# ---------------------------------------------------------------- interventions [model]
if stage interventions model; then
  for ds in hotpot musique 2wiki; do
    [ $ds = 2wiki ] && [ "$HAVE_2WIKI" = 0 ] && continue
    c=$([ $ds = hotpot ] && echo bm25 || echo bm25_$ds)
    for fold in explore confirm; do
      $PY -m src.eval.interventions run --config "$(cfg $c)" \
        --ids "$(ids ${ds}_$fold)" --name interventions_${ds}_$fold
    done
  done
fi

# ---------------------------------------------------------------- reader_ctx [model]
if stage reader_ctx model; then
  $PY -m src.memory.reader_context run --config "$(cfg hybrid_ircot_k20)" \
    --trace results/hybrid_ircot_k20_hotpot_dev_trace.jsonl \
    --ids "$(ids hotpot_explore)" --name reader_ctx_hotpot_explore
  $PY -m src.memory.reader_context run --config "$(cfg hybrid_ircot_k20)" \
    --trace results/hybrid_ircot_k20_hotpot_confirm_trace.jsonl --ids "$(ids hotpot_confirm)" \
    --train-trace results/hybrid_ircot_k20_hotpot_dev_trace.jsonl --train-ids $F/hotpot_explore.txt \
    --name reader_ctx_hotpot_confirm
  # A2's control: the single agent's contexts re-read (Stage 6)
  $PY -m src.memory.reader_context run --config "$(cfg agent)" \
    --trace results/agent_hotpot_explore_trace.jsonl \
    --ids "$(ids hotpot_explore)" --name reader_ctx_agent_hotpot_explore
fi

# ---------------------------------------------------------------- agents [model]
# Stage 6 (4 Nov agents and the memory gates) and Stage 6b (rounds 1-4 and
# ircot's answer read) on exploration and train_hard, then preregistration 3's
# runs on hotpot_confirm and hotpot_confirm2 (docs/preregistration_3.md).
if stage agents model; then
  qa agent        hotpot_explore agent_hotpot_explore
  qa orchestrator hotpot_explore orchestrator_hotpot_explore
  # memory gates A5 (mem) and A7 (mem2): build on the train fold, then read frozen
  for v in mem mem2; do
    qa orchestrator_${v}_build      hotpot_train_mem orchestrator_${v}_build_hotpot_train train
    qa orchestrator_${v}_build_flat hotpot_train_mem orchestrator_${v}_build_flat_hotpot_train train
    for arm in region global flat shuffled; do
      qa orchestrator_${v}_$arm hotpot_explore orchestrator_${v}_${arm}_hotpot_explore
    done
  done
  # Stage 6b round 1
  for c in orchestrator_notes orchestrator_guard orchestrator_notes_guard orchestrator_s1; do
    qa $c hotpot_explore ${c}_hotpot_explore
  done
  qa hybrid_guard hotpot_explore hybrid_ircot_guard_hotpot_explore
  # round 2, round 3 and ircot's answer read, on explore and train_hard
  for c in orchestrator_guard_wide orchestrator_guard_wide_unsup orchestrator_guard_wide_titles; do
    qa $c hotpot_explore ${c}_hotpot_explore
  done
  for c in hybrid_guard_unsup hybrid_guard_titles hybrid_guard_titles_unsup; do
    qa $c hotpot_explore hybrid_ircot_${c#hybrid_}_hotpot_explore
  done
  for c in orchestrator_guard orchestrator_guard_wide orchestrator_guard_chain \
           orchestrator_guard_wide_unsup orchestrator_guard_wide_titles; do
    qa $c hotpot_train_hard ${c}_hotpot_train_hard train
  done
  for c in hybrid_guard hybrid_guard_unsup hybrid_guard_titles hybrid_guard_titles_unsup; do
    qa $c hotpot_train_hard hybrid_ircot_${c#hybrid_}_hotpot_train_hard train
  done
  # round 4 (B8, B9, then both on), on explore and train_hard
  for c in orchestrator_guard_wide_unsup_keepans orchestrator_guard_wide_unsup_thin \
           orchestrator_guard_wide_unsup_keepans_thin; do
    qa $c hotpot_explore ${c}_hotpot_explore
    qa $c hotpot_train_hard ${c}_hotpot_train_hard train
  done
  # preregistration 3, the primary pair first: the frozen agent, the ircot
  # chosen for it, ircot with the agent's answer step, the 4 Nov agent, ircot
  # with the guard; ircot as first run on hotpot_confirm2 only (its
  # hotpot_confirm run is the qa stage's)
  for c in orchestrator_guard_wide_unsup_keepans_thin hybrid_guard_titles_unsup \
           hybrid_guard_unsup orchestrator hybrid_guard; do
    case $c in hybrid_*) r=hybrid_ircot_${c#hybrid_} ;; *) r=$c ;; esac
    qa $c hotpot_confirm ${r}_hotpot_confirm
    qa $c hotpot_confirm2 ${r}_hotpot_confirm2
  done
  qa hybrid hotpot_confirm2 hybrid_ircot_hotpot_confirm2
  # 12-13 Dec. Rounds 5 and 6 (B10 replan, B11 compare read): the agent with
  # both and ircot with B11 on explore and train_hard; B10 and B11 alone on
  # hotpot are read out of the run with both (analyses, src.eval.compose).
  # B10 alone and both on 2wiki_explore, beside N1 (the frozen agent and the
  # chosen ircot on musique_explore and 2wiki_explore).
  KT=orchestrator_guard_wide_unsup_keepans_thin
  qa ${KT}_replan_compare hotpot_explore ${KT}_replan_compare_hotpot_explore
  qa ${KT}_replan_compare hotpot_train_hard ${KT}_replan_compare_hotpot_train_hard train
  qa hybrid_guard_titles_unsup_compare hotpot_explore hybrid_ircot_guard_titles_unsup_compare_hotpot_explore
  qa hybrid_guard_titles_unsup_compare hotpot_train_hard hybrid_ircot_guard_titles_unsup_compare_hotpot_train_hard train
  qa ${KT}_musique musique_explore ${KT}_musique_explore
  qa hybrid_guard_titles_unsup_musique musique_explore hybrid_ircot_guard_titles_unsup_musique_explore
  if [ "$HAVE_2WIKI" = 1 ]; then
    qa ${KT}_2wiki 2wiki_explore ${KT}_2wiki_explore
    qa hybrid_guard_titles_unsup_2wiki 2wiki_explore hybrid_ircot_guard_titles_unsup_2wiki_explore
    qa ${KT}_replan_2wiki 2wiki_explore ${KT}_replan_2wiki_explore
    qa ${KT}_replan_compare_2wiki 2wiki_explore ${KT}_replan_compare_2wiki_explore
    qa hybrid_guard_titles_unsup_compare_2wiki 2wiki_explore hybrid_ircot_guard_titles_unsup_compare_2wiki_explore
  fi
  # preregistration 4: ircot's chain sampled at temperature 0.7 with seeds 1
  # and 2 on both confirmation folds (the vote over them and the greedy run
  # is in analyses, src.eval.vote)
  for fold in hotpot_confirm hotpot_confirm2; do
    for s in 1 2; do
      $PY -m src.eval.run_qa --config "$(cfg hybrid_guard_titles_unsup_t07)" --ids "$(ids $fold)" \
        --seed $s --name hybrid_ircot_guard_titles_unsup_t07s${s}_$fold
    done
  done
fi

# ---------------------------------------------------------------- analyses
if stage analyses cpu; then
  A=(--results-dir "$RES")
  # Part A: the decomposition of the cell (and its plot), the criteria ladder,
  # the stop audit, the preregistered tests, the interventions
  for fold in dev confirm; do
    tag=$([ $fold = dev ] && echo hotpot || echo hotpot_confirm)
    $PY -m src.eval.analyze --dataset $tag ${A[@]+"${A[@]}"} --data-file $HOTPOT \
      --runs bm25_hotpot_$fold bm25_k13_hotpot_$fold hybrid_ircot_hotpot_$fold hybrid_ircot_rerank_hotpot_$fold \
      --closed-book closed_book_hotpot_$fold
    $PY -m src.eval.criteria --dataset $tag ${A[@]+"${A[@]}"} --data-file $HOTPOT \
      --runs closed_book_hotpot_$fold bm25_hotpot_$fold bm25_k13_hotpot_$fold hybrid_ircot_hotpot_$fold hybrid_ircot_rerank_hotpot_$fold
  done
  $PY -m src.eval.analyze --dataset musique ${A[@]+"${A[@]}"} --data-file $MUSIQUE \
    --runs bm25_musique_dev --closed-book closed_book_musique_dev
  # the committed musique dev ladder was made without --data-file: containment
  # there is against the gold string alone, not the aliases (the confirm one has them)
  $PY -m src.eval.criteria --dataset musique ${A[@]+"${A[@]}"} --runs closed_book_musique_dev bm25_musique_dev
  $PY -m src.eval.analyze --dataset musique_confirm ${A[@]+"${A[@]}"} --data-file $MUSIQUE \
    --runs bm25_musique_confirm bm25_k7_musique_confirm hybrid_musique_confirm hybrid_ircot_musique_confirm \
    --closed-book closed_book_musique_confirm
  $PY -m src.eval.criteria --dataset musique_confirm ${A[@]+"${A[@]}"} --data-file $MUSIQUE \
    --runs closed_book_musique_confirm bm25_musique_confirm bm25_k7_musique_confirm hybrid_musique_confirm hybrid_ircot_musique_confirm
  if [ "$HAVE_2WIKI" = 1 ]; then
    $PY -m src.eval.analyze --dataset 2wiki ${A[@]+"${A[@]}"} --data-file $WIKI \
      --runs bm25_2wiki_dev --closed-book closed_book_2wiki_dev
    $PY -m src.eval.criteria --dataset 2wiki ${A[@]+"${A[@]}"} --data-file $WIKI --runs closed_book_2wiki_dev bm25_2wiki_dev
    $PY -m src.eval.analyze --dataset 2wiki_confirm ${A[@]+"${A[@]}"} --data-file $WIKI \
      --runs bm25_2wiki_confirm bm25_k13_2wiki_confirm --closed-book closed_book_2wiki_confirm
    $PY -m src.eval.criteria --dataset 2wiki_confirm ${A[@]+"${A[@]}"} --data-file $WIKI \
      --runs closed_book_2wiki_confirm bm25_2wiki_confirm bm25_k13_2wiki_confirm
  else
    echo "2wiki tables: no data, skipped"
  fi
  $PY -m src.eval.stop_audit --dataset hotpot ${A[@]+"${A[@]}"} --data-file $HOTPOT \
    --runs hybrid_ircot_hotpot_dev hybrid_ircot_hotpot_confirm hybrid_ircot_rerank_hotpot_dev hybrid_ircot_rerank_hotpot_confirm
  $PY -m src.eval.stop_audit --dataset musique ${A[@]+"${A[@]}"} --data-file $MUSIQUE --runs hybrid_ircot_musique_confirm
  if [ "$HAVE_2WIKI" = 1 ]; then
    $PY -m src.eval.prereg ${A[@]+"${A[@]}"}
  else
    echo "prereg: reads the 2wiki confirmation runs' data, skipped"
  fi
  for ds in hotpot musique 2wiki; do
    [ $ds = 2wiki ] && [ "$HAVE_2WIKI" = 0 ] && continue
    df=$([ $ds = hotpot ] && echo $HOTPOT || echo data/processed/${ds}_dev.jsonl)
    for fold in explore confirm; do
      sfx=$([ $fold = explore ] && echo dev || echo confirm)
      $PY -m src.eval.interventions summarize --name interventions_${ds}_$fold ${A[@]+"${A[@]}"} \
        --data-file $df --closed-book closed_book_${ds}_$sfx --bm25-run bm25_${ds}_$sfx
    done
  done
  $PY -m src.memory.reader_context summarize --name reader_ctx_hotpot_explore ${A[@]+"${A[@]}"} \
    --run-qa $RES/hybrid_ircot_k20_hotpot_dev_qa.csv
  $PY -m src.memory.reader_context summarize --name reader_ctx_hotpot_confirm ${A[@]+"${A[@]}"} \
    --run-qa $RES/hybrid_ircot_k20_hotpot_confirm_qa.csv
  $PY -m src.memory.reader_context summarize --name reader_ctx_agent_hotpot_explore ${A[@]+"${A[@]}"}

  # Stage 6b: losses and paired tables, by round (docs/plan.md)
  E=_hotpot_explore; T=_hotpot_train_hard
  losses --out agent_dev_hotpot_explore \
    --runs hybrid_ircot_hotpot_dev hybrid_ircot_guard$E agent$E orchestrator$E orchestrator_notes$E \
           orchestrator_guard$E orchestrator_notes_guard$E orchestrator_s1$E \
    --compare hybrid_ircot_hotpot_dev=orchestrator$E \
    --compare orchestrator$E=orchestrator_notes$E,orchestrator_guard$E,orchestrator_notes_guard$E,orchestrator_s1$E \
    --compare hybrid_ircot_hotpot_dev=hybrid_ircot_guard$E \
    --compare hybrid_ircot_guard$E=orchestrator_guard$E,orchestrator_notes_guard$E \
    --compare orchestrator_guard$E=orchestrator_notes_guard$E \
    --compare orchestrator_notes$E=orchestrator_notes_guard$E
  losses --out agent_dev2_hotpot_explore --runs orchestrator_guard$E orchestrator_guard_wide$E \
    --compare orchestrator_guard$E=orchestrator_guard_wide$E
  losses --out agent_dev2_hotpot_train_hard --data $HOTPOT_TRAIN \
    --runs orchestrator_guard$T orchestrator_guard_wide$T orchestrator_guard_chain$T \
    --compare orchestrator_guard$T=orchestrator_guard_wide$T,orchestrator_guard_chain$T
  losses --out agent_dev2_hotpot_pooled --data $HOTPOT $HOTPOT_TRAIN \
    --compare orchestrator_guard$E+orchestrator_guard$T=orchestrator_guard_wide$E+orchestrator_guard_wide$T
  losses --out agent_dev3_hotpot_explore \
    --runs orchestrator_guard_wide$E orchestrator_guard_wide_unsup$E orchestrator_guard_wide_titles$E \
           hybrid_ircot_guard$E hybrid_ircot_guard_unsup$E hybrid_ircot_guard_titles$E \
    --compare hybrid_ircot_guard$E=orchestrator_guard_wide$E \
    --compare hybrid_ircot_guard_unsup$E=orchestrator_guard_wide_unsup$E \
    --compare hybrid_ircot_guard_titles$E=orchestrator_guard_wide_titles$E \
    --compare orchestrator_guard_wide$E=orchestrator_guard_wide_unsup$E,orchestrator_guard_wide_titles$E \
    --compare hybrid_ircot_guard$E=hybrid_ircot_guard_unsup$E,hybrid_ircot_guard_titles$E
  losses --out agent_dev3_hotpot_train_hard --data $HOTPOT_TRAIN \
    --runs orchestrator_guard_wide$T orchestrator_guard_wide_unsup$T orchestrator_guard_wide_titles$T \
    --compare orchestrator_guard_wide$T=orchestrator_guard_wide_unsup$T,orchestrator_guard_wide_titles$T
  losses --out agent_dev3_hotpot_pooled --data $HOTPOT $HOTPOT_TRAIN \
    --compare orchestrator_guard_wide$E+orchestrator_guard_wide$T=orchestrator_guard_wide_unsup$E+orchestrator_guard_wide_unsup$T,orchestrator_guard_wide_titles$E+orchestrator_guard_wide_titles$T
  losses --out agent_dev3_hotpot_explore_ircot_titles \
    --compare hybrid_ircot_guard_titles$E=orchestrator_guard_wide_unsup$E,orchestrator_guard_wide$E
  # ircot's answer read: each candidate against G, then the round 3 agent against each
  AG=orchestrator_guard_wide_unsup
  for fold in explore train_hard pooled; do
    case $fold in
      explore)    s() { echo "$1$E"; }; data=(--data $HOTPOT) ;;
      train_hard) s() { echo "$1$T"; }; data=(--data $HOTPOT_TRAIN) ;;
      pooled)     s() { echo "$1$E+$1$T"; }; data=(--data $HOTPOT $HOTPOT_TRAIN) ;;
    esac
    G=$(s hybrid_ircot_guard); GU=$(s hybrid_ircot_guard_unsup)
    GT=$(s hybrid_ircot_guard_titles); GTU=$(s hybrid_ircot_guard_titles_unsup)
    runs=(); [ $fold != pooled ] && runs=(--runs $G $GU $GT $GTU)
    losses --out ircot_read_hotpot_$fold ${data[@]+"${data[@]}"} ${runs[@]+"${runs[@]}"} \
      --compare $G=$GU,$GT,$GTU \
      --compare $G=$(s $AG) --compare $GU=$(s $AG) --compare $GT=$(s $AG) --compare $GTU=$(s $AG)
    losses --out ircot_read_hotpot_${fold}_b6_on_titles ${data[@]+"${data[@]}"} --compare $GT=$GTU
  done
  # round 4: B8 and B9 against the round 3 agent, then both on against B8 and
  # against round 3, then the agent against the confirmation's two ircots
  R3=orchestrator_guard_wide_unsup; KA=${R3}_keepans; TH=${R3}_thin; KT=${R3}_keepans_thin
  losses --out agent_dev4_hotpot_explore --runs $R3$E $KA$E $TH$E --compare $R3$E=$KA$E,$TH$E
  losses --out agent_dev4_hotpot_train_hard --data $HOTPOT_TRAIN \
    --runs $R3$T $KA$T $TH$T --compare $R3$T=$KA$T,$TH$T
  losses --out agent_dev4_hotpot_pooled --data $HOTPOT $HOTPOT_TRAIN \
    --compare $R3$E+$R3$T=$KA$E+$KA$T,$TH$E+$TH$T
  losses --out agent_dev4_both_hotpot_explore --runs $KA$E $KT$E \
    --compare $KA$E=$KT$E --compare $R3$E=$KT$E
  losses --out agent_dev4_both_hotpot_train_hard --data $HOTPOT_TRAIN --runs $KA$T $KT$T \
    --compare $KA$T=$KT$T --compare $R3$T=$KT$T
  losses --out agent_dev4_both_hotpot_pooled --data $HOTPOT $HOTPOT_TRAIN \
    --compare $KA$E+$KA$T=$KT$E+$KT$T --compare $R3$E+$R3$T=$KT$E+$KT$T
  losses --out agent_dev4_vs_ircot_hotpot_pooled --data $HOTPOT $HOTPOT_TRAIN \
    --compare hybrid_ircot_guard_titles_unsup$E+hybrid_ircot_guard_titles_unsup$T=$KT$E+$KT$T \
    --compare hybrid_ircot_guard_unsup$E+hybrid_ircot_guard_unsup$T=$KT$E+$KT$T
  # preregistration 3: each confirmation fold, then both pooled (P1 is the
  # first --compare, P2 and P3 the next two, Holm over those two by hand)
  for fold in confirm confirm2 pooled; do
    case $fold in
      pooled) s() { echo "$1_hotpot_confirm+$1_hotpot_confirm2"; }; runs=() ;;
      *)      s() { echo "$1_hotpot_$fold"; }
              runs=(--runs $(s $KT) $(s orchestrator)) ;;
    esac
    IT=$(s hybrid_ircot_guard_titles_unsup); IB6=$(s hybrid_ircot_guard_unsup)
    A0=$(s orchestrator); IG=$(s hybrid_ircot_guard)
    losses --out agent_confirm_hotpot_$fold ${runs[@]+"${runs[@]}"} \
      --compare "$IT=$(s $KT)" --compare "$IB6=$(s $KT)" --compare "$A0=$(s $KT)" \
      --compare "$(s hybrid_ircot)=$A0" --compare "$IG=$IT,$IB6"
  done
  # 12-13 Dec, rounds 5 and 6: B10 (replan) and B11 (compare read) alone read
  # out of the run with both, the control put back on what the other touches
  RP=${KT}_replan; CP=${KT}_compare; RC=${KT}_replan_compare
  IT=hybrid_ircot_guard_titles_unsup; ITC=${IT}_compare
  for f in $E $T; do
    $PY -m src.eval.compose --results "$RES" --base $KT$f --arm $RC$f --plan one --out $RP$f
    $PY -m src.eval.compose --results "$RES" --base $KT$f --arm $RC$f --plan more --out $CP$f
  done
  # each comparison its own Holm group, as the committed tables were made
  losses --out agent_dev5_hotpot_explore --runs $KT$E $RP$E --compare $KT$E=$RP$E
  losses --out agent_dev5_hotpot_train_hard --data $HOTPOT_TRAIN --runs $KT$T $RP$T --compare $KT$T=$RP$T
  losses --out agent_dev5_hotpot_pooled --data $HOTPOT $HOTPOT_TRAIN --compare $KT$E+$KT$T=$RP$E+$RP$T
  losses --out agent_dev6_hotpot_explore --runs $KT$E $CP$E $RC$E --compare $KT$E=$CP$E --compare $KT$E=$RC$E
  losses --out agent_dev6_hotpot_train_hard --data $HOTPOT_TRAIN --runs $KT$T $CP$T $RC$T \
    --compare $KT$T=$CP$T --compare $KT$T=$RC$T
  losses --out agent_dev6_hotpot_pooled --data $HOTPOT $HOTPOT_TRAIN \
    --compare $KT$E+$KT$T=$CP$E+$CP$T --compare $KT$E+$KT$T=$RC$E+$RC$T
  losses --out ircot_dev6_hotpot_explore --runs $IT$E $ITC$E \
    --compare $IT$E=$ITC$E --compare $IT$E=$RC$E --compare $ITC$E=$RC$E
  losses --out ircot_dev6_hotpot_train_hard --data $HOTPOT_TRAIN --runs $IT$T $ITC$T \
    --compare $IT$T=$ITC$T --compare $IT$T=$RC$T --compare $ITC$T=$RC$T
  losses --out ircot_dev6_hotpot_pooled --data $HOTPOT $HOTPOT_TRAIN \
    --compare $IT$E+$IT$T=$ITC$E+$ITC$T --compare $IT$E+$IT$T=$RC$E+$RC$T --compare $ITC$E+$ITC$T=$RC$E+$RC$T
  # N1 on musique: the frozen agent against the chosen ircot, and by place
  M=_musique_explore
  losses --out n1_musique_explore --data $MUSIQUE --runs $IT$M $KT$M --compare $IT$M=$KT$M
  $PY -m src.eval.agent_moves --results "$RES" --data $MUSIQUE --out n1_musique_explore_moves --pair n1_musique $IT$M $KT$M
  # the composed round 6 run on 2wiki_explore reads the two committed runs only
  # (no data file), so it runs without the 2wiki zip
  W=_2wiki_explore
  $PY -m src.eval.compose --results "$RES" --base $KT$W --arm $RC$W --plan more --out $CP$W
  if [ "$HAVE_2WIKI" = 1 ]; then
    # the same on 2wiki_explore (not run on linux: the groupings below are
    # read from the committed paired tables and have not been checked here)
    losses --out n1_2wiki_explore --data $WIKI --runs $IT$W $KT$W --compare $IT$W=$KT$W
    $PY -m src.eval.agent_moves --results "$RES" --data $WIKI --out n1_2wiki_explore_moves --pair n1_2wiki $IT$W $KT$W
    losses --out agent_dev5_2wiki_explore --data $WIKI --runs $KT$W $RP$W --compare $KT$W=$RP$W
    losses --out agent_dev6_2wiki_explore --data $WIKI --runs $KT$W $CP$W $RC$W --compare $KT$W=$CP$W --compare $KT$W=$RC$W
    losses --out ircot_dev6_2wiki_explore --data $WIKI --runs $IT$W $ITC$W \
      --compare $IT$W=$ITC$W --compare $IT$W=$RC$W --compare $ITC$W=$RC$W
    A3() { echo "$1$W+$1$E+$1$T"; }
    losses --out agent_dev6_pooled --data $WIKI $HOTPOT $HOTPOT_TRAIN \
      --compare $(A3 $KT)=$(A3 $CP) --compare $(A3 $KT)=$(A3 $RC)
    losses --out ircot_dev6_pooled --data $WIKI $HOTPOT $HOTPOT_TRAIN \
      --compare $(A3 $IT)=$(A3 $ITC) --compare $(A3 $IT)=$(A3 $RC) --compare $(A3 $ITC)=$(A3 $RC) \
      --compare $(A3 $IT)=$(A3 $KT)
  else
    echo "2wiki rounds 5 and 6 and N1: no data, skipped"
  fi
  # preregistration 4: ircot voted over its greedy chain and two sampled ones,
  # then M1 (the frozen agent against the vote) and the vote and each chain
  # against the greedy one, by fold and pooled
  for f in hotpot_confirm hotpot_confirm2; do
    $PY -m src.eval.vote --results "$RES" --runs ${IT}_$f ${IT}_t07s1_$f ${IT}_t07s2_$f --out ${IT}_vote3_$f
    losses --out agent_calls_$f --runs ${IT}_$f ${IT}_vote3_$f ${KT}_$f \
      --compare ${IT}_vote3_$f=${KT}_$f --compare ${IT}_$f=${IT}_vote3_$f \
      --compare ${IT}_$f=${IT}_t07s1_$f --compare ${IT}_$f=${IT}_t07s2_$f
  done
  P() { echo "$1_hotpot_confirm+$1_hotpot_confirm2"; }
  losses --out agent_calls_hotpot_pooled --compare $(P ${IT}_vote3)=$(P $KT) --compare $(P $IT)=$(P ${IT}_vote3) \
    --compare $(P $IT)=$(P ${IT}_t07s1) --compare $(P $IT)=$(P ${IT}_t07s2)
  # From the traces (explore fold only)
  $PY -m src.eval.agent_traces --results "$RES" --run orchestrator_guard_wide$E --out agent_traces_hotpot_explore
  $PY -m src.eval.agent_reads --results "$RES" --run orchestrator_guard_wide_unsup$E --out agent_reads_hotpot_explore
  $PY -m src.eval.agent_reads --results "$RES" --run hybrid_ircot_guard_unsup$E --out agent_reads_ircot_hotpot_explore
  $PY -m src.eval.agent_misses --results "$RES" --run orchestrator_guard_wide_unsup_keepans_thin$E --out agent_misses_hotpot_explore --shape
  $PY -m src.eval.agent_reads --results "$RES" --run orchestrator_guard_wide_unsup_keepans_thin$E --out agent_reads_dev4_hotpot_explore
  $PY -m src.eval.agent_moves --results "$RES" --base orchestrator_guard_wide_unsup$E \
      --arm orchestrator_guard_wide_unsup_keepans_thin$E --out agent_moves_dev4_hotpot_explore
  # every round's arms against their controls, wins and losses by place (9 Dec)
  O=orchestrator; U=orchestrator_guard_wide_unsup
  $PY -m src.eval.agent_moves --results "$RES" --out agent_moves_rounds_hotpot_explore \
      --pair r1_notes $O$E ${O}_notes$E --pair r1_guard $O$E ${O}_guard$E \
      --pair r1_notes_guard $O$E ${O}_notes_guard$E --pair r1_one_search $O$E ${O}_s1$E \
      --pair r2_wide ${O}_guard$E ${O}_guard_wide$E --pair r3_unsup ${O}_guard_wide$E $U$E \
      --pair r3_titles ${O}_guard_wide$E ${O}_guard_wide_titles$E \
      --pair r4_keepans $U$E ${U}_keepans$E --pair r4_thin $U$E ${U}_thin$E \
      --pair r4_both_vs_keepans ${U}_keepans$E ${U}_keepans_thin$E --pair r1_to_r4 $O$E ${U}_keepans_thin$E
  $PY -m src.eval.agent_drops --results "$RES" --run orchestrator_guard_wide_unsup_keepans_thin$E --out agent_drops_hotpot_explore
  $PY -m src.eval.agent_plans --results "$RES" --run orchestrator_guard_wide_unsup_keepans_thin$E \
      --base orchestrator$E --out agent_plans_hotpot_explore
  $PY -m src.eval.agent_echoes --results "$RES" --out agent_echoes_hotpot_explore \
      --runs orchestrator$E orchestrator_notes$E orchestrator_guard$E orchestrator_notes_guard$E \
      orchestrator_guard_wide_unsup_keepans_thin$E \
      --compare orchestrator$E=orchestrator_notes$E --compare orchestrator_guard$E=orchestrator_notes_guard$E
  # From the traces, held out (after preregistration 3): the explore counts
  # on the two confirmation folds
  $PY -m src.eval.agent_heldout --results "$RES" --out agent_heldout_hotpot \
      --group explore=$KT$E --group confirm=${KT}_hotpot_confirm --group confirm2=${KT}_hotpot_confirm2 \
      --heldout confirm confirm2
  $PY -m src.eval.agent_plans --results "$RES" --run ${KT}_hotpot_confirm+${KT}_hotpot_confirm2 \
      --base orchestrator_hotpot_confirm+orchestrator_hotpot_confirm2 --out agent_plans_hotpot_heldout
  $PY -m src.eval.agent_misses --results "$RES" --run ${KT}_hotpot_confirm+${KT}_hotpot_confirm2 \
      --out agent_misses_hotpot_heldout --shape
  $PY -m src.eval.agent_drops --results "$RES" --run ${KT}_hotpot_confirm+${KT}_hotpot_confirm2 \
      --out agent_drops_hotpot_heldout
  # comparison questions by what the gold is, against ircot and the 4 Nov
  # agent (and the single agent, which only ran on explore)
  $PY -m src.eval.agent_comparisons --results "$RES" --out agent_comparisons_hotpot_explore --agent $KT$E \
      --runs single=agent$E a0=orchestrator$E it=hybrid_ircot_guard_titles_unsup$E ib6=hybrid_ircot_guard_unsup$E
  HO() { echo "$1_hotpot_confirm+$1_hotpot_confirm2"; }
  $PY -m src.eval.agent_comparisons --results "$RES" --out agent_comparisons_hotpot_heldout --agent "$(HO $KT)" \
      --runs a0="$(HO orchestrator)" it="$(HO hybrid_ircot_guard_titles_unsup)" \
      ib6="$(HO hybrid_ircot_guard_unsup)" i="$(HO hybrid_ircot)"
  # the confirmation's contrasts by place, held out and on explore (10 Dec)
  $PY -m src.eval.agent_moves --results "$RES" --out agent_moves_confirm_hotpot \
      --pair p1_heldout "$(HO hybrid_ircot_guard_titles_unsup)" "$(HO $KT)" \
      --pair p2_heldout "$(HO hybrid_ircot_guard_unsup)" "$(HO $KT)" \
      --pair p3_heldout "$(HO orchestrator)" "$(HO $KT)" \
      --pair a0_vs_ircot_heldout "$(HO hybrid_ircot)" "$(HO orchestrator)" \
      --pair p1_explore hybrid_ircot_guard_titles_unsup$E $KT$E \
      --pair p2_explore hybrid_ircot_guard_unsup$E $KT$E \
      --pair p3_explore orchestrator$E $KT$E
  # what each side read where P1 is won or lost in the read (11 Dec)
  $PY -m src.eval.agent_against --results "$RES" --out agent_against_p1_hotpot_heldout \
      --base "$(HO hybrid_ircot_guard_titles_unsup)" --arm "$(HO $KT)"
  $PY -m src.eval.agent_against --results "$RES" --out agent_against_p1_hotpot_explore \
      --base hybrid_ircot_guard_titles_unsup$E --arm $KT$E
  # how far the lookups got along musique's gold hops, N1's explore runs (13 Dec)
  $PY -m src.eval.agent_hops --results "$RES" --data-file $MUSIQUE --out agent_hops_musique_explore \
      --run ${KT}_musique_explore --base hybrid_ircot_guard_titles_unsup_musique_explore
  # the read with the string there on musique, against the gold hops, both N1 runs (14 Dec)
  $PY -m src.eval.agent_hop_reads --results "$RES" --data-file $MUSIQUE --out agent_hop_reads_musique_explore \
      --runs ${KT}_musique_explore hybrid_ircot_guard_titles_unsup_musique_explore
  # the never retrieved on musique, by what the searches asked of the bridge, both N1 runs (15 Dec)
  $PY -m src.eval.agent_hop_misses --results "$RES" --data-file $MUSIQUE --out agent_hop_misses_musique_explore \
      --run ${KT}_musique_explore --base hybrid_ircot_guard_titles_unsup_musique_explore
  # the dropped on musique, by who was shown the answer's paragraph and what was asked, both N1 runs (16 Dec)
  $PY -m src.eval.agent_hop_drops --results "$RES" --data-file $MUSIQUE --out agent_hop_drops_musique_explore \
      --run ${KT}_musique_explore --base hybrid_ircot_guard_titles_unsup_musique_explore
  # the plan's #k graph against musique's gold graph, by question type, both N1 runs (17 Dec)
  $PY -m src.eval.agent_hop_plans --results "$RES" --data-file $MUSIQUE --out agent_hop_plans_musique_explore \
      --run ${KT}_musique_explore --base hybrid_ircot_guard_titles_unsup_musique_explore
  # the read losses of the agent with B10 and B11 by the read that answered, and what the
  # compare reads wrote where wrong, hotpot and 2wiki (the compare table reads qa.csv only) (22 Dec)
  $PY -m src.eval.agent_compare --results "$RES" --out agent_compare_explore \
      --run ${KT}_replan_compare$E --control $KT$E \
      --compare-runs ${KT}_replan_compare$E hybrid_ircot_guard_titles_unsup_compare$E \
      ${KT}_replan_compare_2wiki_explore hybrid_ircot_guard_titles_unsup_compare_2wiki_explore
  # the dropped of the agent with B10 and B11, with the planner's follow-up and the
  # moves against the frozen agent on the same ids (23 Dec)
  $PY -m src.eval.agent_drops --results "$RES" --run ${KT}_replan_compare$E --control $KT$E \
      --out agent_drops_dev6_hotpot_explore
  # the never retrieved of the agent with B10 and B11, what each lookup's later search
  # asked, and the moves against the frozen agent on the same ids (24 Dec)
  $PY -m src.eval.agent_never --results "$RES" --run ${KT}_replan_compare$E --control $KT$E \
      --out agent_never_dev6_hotpot_explore
  # the plan of the agent with B10 and B11: shape by question type paired with the frozen
  # agent on the same plans, and how its lookups ended (the cap, the follow-up) (25 Dec)
  $PY -m src.eval.agent_plans --results "$RES" --run ${KT}_replan_compare$E --base $KT$E \
      --out agent_plans_dev6_hotpot_explore
  $PY -m src.eval.agent_ends --results "$RES" --run ${KT}_replan_compare$E --control $KT$E \
      --out agent_ends_dev6_hotpot_explore
  # what each answer the agent with B10 and B11 pasted into a later lookup had behind it
  # (kept, added by B8, only shown, nowhere), beside the frozen agent on the same plans (27 Dec)
  $PY -m src.eval.agent_handoffs --results "$RES" --run ${KT}_replan_compare$E --control $KT$E \
      --out agent_handoffs_dev6_hotpot_explore
  # whether each handed-on answer is the kind its lookup asked for: a lookup that names
  # its own answer, an entity of the question, a date or number against words (29 Dec)
  $PY -m src.eval.agent_handoff_types --results "$RES" --run ${KT}_replan_compare$E --control $KT$E \
      --out agent_handoff_types_dev6_hotpot_explore
  # how many calls of the agent with B10 and B11 come after its final answer, or the gold,
  # was already in hand, beside the frozen agent on the same ids (30 Dec)
  $PY -m src.eval.agent_stops --results "$RES" --run ${KT}_replan_compare$E --control $KT$E \
      --out agent_stops_dev6_hotpot_explore
  # what the reader answers with no retrieval (closed book) across the agent's outcomes,
  # its cell, its moves against the frozen agent and its handoffs; musique beside it (31 Dec)
  $PY -m src.eval.agent_known --results "$RES" --run ${KT}_replan_compare$E --control $KT$E \
      --closed closed_book_hotpot_dev --out agent_known_dev6_hotpot_explore
  $PY -m src.eval.agent_known --results "$RES" --data $MUSIQUE --run $KT$M \
      --closed closed_book_musique_dev --out agent_known_frozen_musique_explore
  # what each lookup's second search repeats of its first, and what a second search that
  # held the first one's sentences back would show: the pools searched again with the run's
  # retriever, no model; about 12 minutes on 4 cores, so --smoke skips it (1 Jan)
  if [ "$SMOKE" = 1 ]; then
    echo "agent second: searches all 500 pools again, skipped under --smoke"
  else
    $PY -m src.eval.agent_second --results "$RES" --config configs/${KT}_replan_compare.yaml \
        --run ${KT}_replan_compare$E --control $KT$E --out agent_second_dev6_hotpot_explore
  fi
  # the memory gates A5 and A7 (Stage 6)
  if [ "$SMOKE" = 0 ]; then
    $PY scripts/memory_eval.py
    $PY scripts/memory_eval.py --tag mem2
  fi
fi

# ---------------------------------------------------------------- memory
# The experience logs are not committed (.gitignore); backfill rebuilds them
# from the committed traces with the shadow arms re-run (bm25, dense on cpu or
# mps), and exits 1 if any hop differs from the trace.
if stage memory cpu; then
  MEM=$RES/memory
  mkdir -p "$MEM"
  $PY -m src.memory.backfill --run bm25_arms_hotpot_dev --config "$(cfg bm25_arms_hotpot)" \
    --data-file $HOTPOT ${NSMOKE[@]+"${NSMOKE[@]}"} --out $MEM/bm25_arms_hotpot_dev_experience.jsonl
  $PY -m src.memory.backfill --run bm25_arms_musique_dev --config "$(cfg bm25_arms_musique)" \
    --data-file $MUSIQUE ${NSMOKE[@]+"${NSMOKE[@]}"} --out $MEM/bm25_arms_musique_dev_experience.jsonl
  if [ "$SMOKE" = 0 ]; then
    for ds in hotpot musique; do
      rec=$MEM/bm25_arms_${ds}_dev_experience.jsonl
      # hotpot's routed table has the dense-neighbour rows (byte-identical with
      # the flag, 29 Nov); musique's committed one predates them and the
      # interval columns, so its call is left as it was
      dn=(); [ $ds = hotpot ] && dn=(--dense-neighbours)
      $PY -m src.memory.arms --records $rec --dataset $ds ${dn[@]+"${dn[@]}"} --out-dir "$RES"
      # hotpot's 50-case hand-audit sample comes with its failure table
      au=(); [ $ds = hotpot ] && au=(--audit 50)
      $PY -m src.memory.failures --records $rec --dataset $ds ${au[@]+"${au[@]}"} --out-dir "$RES"
      $PY -m src.memory.lookalike natural --records $rec --dataset $ds --out-dir "$RES"
      $PY -m src.memory.stream --records $rec --dataset $ds --out-dir "$RES"
      $PY -m src.memory.lookalike natural --records $rec --dataset $ds --dense-neighbours --out-dir "$RES"
    done
    # the stream with qtype taken out (Stage 5, 13 Nov)
    $PY -m src.memory.stream --records $MEM/bm25_arms_hotpot_dev_experience.jsonl --dataset hotpot \
      --no-qtype --out-dir "$RES"
    # the twins of the first 500 hotpot questions as the stream (Stage 5): the
    # twin file, its arms run (no generation; qa, trace and log under
    # results/memory/), then the stream over the exploration fold and its twins
    $PY -m data.make_twins --dataset hotpotqa --n 500 --kinds distractor_para alias
    $PY -m src.eval.run_qa --config "$(cfg bm25_arms_hotpot_twins)" --backend none
    $PY -m src.memory.stream --records $MEM/bm25_arms_hotpot_dev_experience.jsonl --dataset hotpot \
      --twin-records $MEM/bm25_arms_hotpot_twins_experience.jsonl --ids $F/hotpot_explore.txt --out-dir "$RES"
    $PY -m src.memory.drift --records-a $MEM/bm25_arms_hotpot_dev_experience.jsonl --dataset-a hotpot \
      --records-b $MEM/bm25_arms_musique_dev_experience.jsonl --dataset-b musique --out-dir "$RES"
  fi
  # The Mac's own arms logs (bm25_arms_{hotpot,musique}_mac, 4 Oct). Their bm25
  # lists order some runs of equal scores otherwise than linux does (against the
  # linux traces: hotpot 270 of 1500 lists, 44 of them another id set; musique 58
  # and 19), so backfill reproduces them on the Mac only. On linux the musique
  # one is replayed with those questions left out (--allow-mismatch, exit 1 when
  # any are): the musique_replay tables (14 Nov, 2359 of 2417).
  $PY -m src.memory.backfill --run bm25_arms_musique_mac --config "$(cfg bm25_arms_musique)" \
    --data-file $MUSIQUE ${NSMOKE[@]+"${NSMOKE[@]}"} --allow-mismatch \
    --out $MEM/bm25_arms_musique_replay_experience.jsonl || [ $? -eq 1 ]
  if [ "$SMOKE" = 0 ]; then
    rec=$MEM/bm25_arms_musique_replay_experience.jsonl
    $PY -m src.memory.arms --records $rec --dataset musique_replay --dense-neighbours --out-dir "$RES"
    $PY -m src.memory.stream --records $rec --dataset musique_replay --out-dir "$RES"
    $PY -m src.memory.stream --records $rec --dataset musique_replay --no-qtype --out-dir "$RES"
  fi
  if [ "$ON_MAC" = 1 ]; then
    for ds in hotpot musique; do
      f=$HOTPOT; [ $ds = musique ] && f=$MUSIQUE
      $PY -m src.memory.backfill --run bm25_arms_${ds}_mac --config "$(cfg bm25_arms_$ds)" \
        --data-file $f ${NSMOKE[@]+"${NSMOKE[@]}"} --out $MEM/bm25_arms_${ds}_mac_experience.jsonl
      if [ "$SMOKE" = 0 ]; then
        $PY -m src.memory.arms --records $MEM/bm25_arms_${ds}_mac_experience.jsonl \
          --dataset ${ds}_mac --out-dir "$RES"
      fi
    done
    if [ "$SMOKE" = 0 ]; then
      # fit on the exploration fold, score on the confirmation fold (one split)
      $PY -m src.memory.arms --records $MEM/bm25_arms_musique_mac_experience.jsonl \
        --dataset musique_mac --train-ids $F/musique_explore.txt --eval-ids $F/musique_confirm.txt \
        --out-dir "$RES/arms_foldsplit"
    fi
  else
    echo "memory: the _mac tables need the Mac (bm25 tie order), skipped"
  fi
fi

# ---------------------------------------------------------------- plots
# The cell's decomposition plots come out of `analyses`; here the 2x2 and the
# per-hop plot of every committed run are redrawn from its qa.csv and
# per_hop.json, and the serving sweep's pareto plot from its csv.
if stage plots cpu; then
  $PY scripts/plots.py --results "$RES"
fi

[ "$DRY" = 1 ] || { echo; echo "done (results in $RES)"; }
