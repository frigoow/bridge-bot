#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p runs checkpoints

LOG="runs/overnight_v2_stage67.log"
exec > >(tee "$LOG") 2>&1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=".venv/bin/python"

SUIT_BEL="checkpoints/suit_rich_belief_v3_best.bin"
if [[ ! -f "$SUIT_BEL" ]]; then SUIT_BEL="checkpoints/suit_rich_belief_v3.bin"; fi

echo "================================================================"
echo "Overnight v2 STAGES 6-7 (Using winning NT DMC 16M FastPolicy: +0.410 IMPs/bd)"
echo "  Suit: checkpoints/suit_rich_exit4_fast.bin + ${SUIT_BEL}"
echo "  NT:   checkpoints/nt_rich_dmc16m_fast.bin (skipped regressed nt_rich_exit3)"
echo "  Stage 6: NT Rich BeliefNet v4 (2M deals, 629/78 raw-auction+play GRU, bidinfo drop/noise)"
echo "  Stage 7: Final Unseen Showdown (1,000 All-Strain + 292 BBO Daylongs)"
echo "Started: $(date)"
echo "================================================================"

echo ""
echo "=== STAGE 6: NT Rich BeliefNet v4 (2M deals, 629/78 raw-auction+play GRU, bidinfo drop=0.15 noise=0.10) ==="
PYTHONPATH=build:python "$PY" -u -m bridge.train_belief \
  --rich \
  --ben-deals data/ben_nt_train_500k.bin \
  --eval-ben-deals data/ben_nt_eval_1000.bin \
  --actor-fast checkpoints/nt_rich_dmc16m_fast.pt --actor-h1 512 --actor-h2 256 \
  --resume checkpoints/nt_auc_belief_v3_best.pt \
  --episodes 2000000 --envs 1024 --threads 16 \
  --state-hidden 384 --gru-hidden 192 \
  --lr 3.5e-4 --min-lr 1.5e-5 --sample-temp 0.40 \
  --bidinfo-drop 0.15 --bidinfo-noise 0.10 \
  --eval-every 200 --out checkpoints/nt_rich_belief_v4.bin --seed 1207

NT_BEL="checkpoints/nt_rich_belief_v4_best.bin"
if [[ ! -f "$NT_BEL" ]]; then NT_BEL="checkpoints/nt_rich_belief_v4.bin"; fi
echo "Selected NT Rich BeliefNet v4: $NT_BEL"

echo ""
echo "=== STAGE 7: Final Unseen Showdown (Rich 629/78 Minimal 2-Comp vs ben_dds_auc & vs Previous 585/54) ==="
NEW_SPEC="shared_auc+search:16:pool=6:dds13:rex13:sfast=checkpoints/suit_rich_exit4_fast.bin:nfast=checkpoints/nt_rich_dmc16m_fast.bin:sbelief=${SUIT_BEL}:nbelief=${NT_BEL}:bdraw:sbt=2.0:nbt=1.0:bw=0.25:pb=0.04:norace"
OLD_SPEC="shared_auc+search:16:pool=6:dds13:rex13:sfast=checkpoints/suit_auc_exit2_fast.bin:nfast=checkpoints/nt_auc_dmc8m_fast.bin:sbelief=checkpoints/suit_auc_belief_v2_best.bin:nbelief=checkpoints/nt_auc_belief_v3_best.bin:bdraw:sbt=2.0:nbt=1.0:bw=0.25:pb=0.04:norace"

echo "--- 7a. Rich 16w vs ben_dds_auc:16:6 (1,000 unseen All-Strain) ---"
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "$NEW_SPEC" --b "ben_dds_auc:16:6" \
  --ben-deals data/ben_all_eval_1000.bin --deals 1000 --seed 1000 --threads 16

echo "--- 7b. Rich 16w vs Old 585/54 16w (1,000 unseen All-Strain) ---"
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "$NEW_SPEC" --b "$OLD_SPEC" \
  --ben-deals data/ben_all_eval_1000.bin --deals 1000 --seed 1000 --threads 16

echo "--- 7c. Rich 16w vs ben_dds_auc:16:6 (292 unseen BBO Daylongs) ---"
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "$NEW_SPEC" --b "ben_dds_auc:16:6" \
  --pbn data/eval_bbo_unseen.pbn --deals 292 --seed 1000 --threads 16

echo "--- 7d. Rich 16w vs Old 585/54 16w (292 unseen BBO Daylongs) ---"
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "$NEW_SPEC" --b "$OLD_SPEC" \
  --pbn data/eval_bbo_unseen.pbn --deals 292 --seed 1000 --threads 16

echo ""
echo "================================================================"
echo "Overnight v2 STAGES 6-7 (Rich Raw-Auction 629/78) COMPLETE: $(date)"
echo "================================================================"
