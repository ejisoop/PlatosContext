#!/usr/bin/env bash
# Reproduce every result, table, figure and checkpoint, in order. Steps are skipped if their output exists
# (delete the output to re-run a step).
#
#   ./reproduce.sh            # all stages, on GPU $CUDA_VISIBLE_DEVICES (default 0)
#   ./reproduce.sh transfer   # one stage: align | transfer | followups | learned | maps | figures
#
# Needs one >=40 GB GPU (the 7B steps load one 7B model at a time; everything else fits in 16 GB).
# Approximate wall-clock on one L40S: align 1.5 h (the two Mamba hybrids dominate), transfer 25 min,
# followups 1 h, learned 1.1 h, maps 6 min, figures 2 min (CPU).
set -euo pipefail
cd "$(dirname "$0")"
# Python 3.11. Install with:  uv venv -p 3.11 .venv && uv pip install -r requirements.txt
# (torch wheel for CUDA 12.6; use the matching wheel for your CUDA from https://pytorch.org)
PY=${PY:-.venv/bin/python}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$PWD/hf_cache} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs results figures reps
STAGE=${1:-all}

gpu() {  # gpu NAME cmd...
  local name=$1; shift
  echo "[$(date '+%T')] $name"
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$@" > "logs/$name.log" 2>&1
}
want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }

if want align; then  # cross-model alignment vs number of demonstrations (RQ3)
  while read -r model name bs; do
    [ -f "reps/$name.npy" ] || gpu "extract_$name" $PY extract.py "$model" "$name" --bs "$bs"
  done <<'M'
Qwen/Qwen2.5-1.5B qwen25_1p5b 32
Qwen/Qwen3-1.7B-Base qwen3_1p7b 32
ibm-granite/granite-4.0-h-1b-base granite4h_1b 2
tiiuae/Falcon-H1-1.5B-Base falconh1_1p5b 2
LiquidAI/LFM2-1.2B lfm2_1p2b 32
M
  [ -f results/alignment.csv ] || { echo "analyze"; $PY analyze.py > logs/analyze.log 2>&1; }
  [ -f results/alignment_depth_profile.csv ] || { echo "alignment_controls"; $PY alignment_controls.py > logs/alignment_controls.log 2>&1; }
fi

if want transfer; then  # main transfer experiment: 5 models, 20 directed pairs (RQ1, RQ2)
  [ -f results/exp_transfer.parquet ] || gpu exp_transfer $PY exp_transfer.py
fi

if want followups; then  # copy-prompt maps, generic-text scaling, 7B cross-family pair (RQ2)
  [ -f results/exp_transfer_vocab.parquet ] || gpu vocab $PY exp_transfer.py --tag vocab \
    --methods zs,icl,shuf,rand,icl_loto,copy_out,copy_in,copy_out_loto,copy_in_loto
  [ -f results/exp_transfer_genscale.parquet ] || gpu genscale $PY exp_transfer.py --tag genscale \
    --depths 0.8 --methods icl,generic --gen_sizes 800,2400,8000
  [ -f results/exp_transfer_7b.parquet ] || gpu 7b $PY exp_transfer.py --tag 7b \
    --models qwen25_7b,olmo2_7b --methods ALL_EXT
fi

if want learned; then  # learned maps (ridge / MLP / end-to-end) vs PCA + Procrustes
  [ -f results/exp_learned_a.parquet ] || gpu learned_a $PY exp_learned.py \
    --recipients qwen25_0p5b,qwen25_1p5b,qwen3_0p6b --tag a
  [ -f results/exp_learned_b.parquet ] || gpu learned_b $PY exp_learned.py --recipients qwen3_1p7b,lfm2_1p2b --tag b
  [ -f results/exp_learned_7b.parquet ] || gpu learned_7b $PY exp_learned.py --models qwen25_7b,olmo2_7b --tag 7b
fi

if want maps; then  # end-to-end training curves and the released map checkpoints
  [ -f results/e2e_curves.parquet ] || gpu e2e_curves $PY e2e_curves.py
  [ -f results/checkpoint_check.csv ] || gpu save_maps $PY save_maps.py
fi

if want figures; then  # CPU only, from results/
  $PY make_tables.py && $PY make_figures.py
fi
echo "done"
