#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p runs checkpoints

LOG="runs/overnight_v2.log"
exec > >(tee "$LOG") 2>&1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=".venv/bin/python"

echo "================================================================"
echo "Overnight v2 (Rich Raw-Auction 629-dim State + 78-dim [Auction..., Play...] GRU)"
echo "  Stage 1: Suit ExIt Gen 3 (12k deals, w=32 bdraw+auction_v1+rtemp, 629/78)"
echo "  Stage 2: Suit BeliefNet v3 (2M deals, raw-auction+play GRU, bidinfo drop/noise)"
echo "  Stage 3: Suit ExIt Gen 4 (12k deals, teacher=rich exit3 + belief_v3)"
echo "  Stage 4: NT DMC 8M -> 16M (629/78 warm-start) + direct distillation"
echo "  Stage 5: NT ExIt Gen 3 (12k deals, w=32 bdraw+auction_v1+rtemp, 629/78)"
echo "  Stage 6: NT BeliefNet v4 (2M deals, raw-auction+play GRU, bidinfo drop/noise)"
echo "  Stage 7: Final Unseen Showdown (1,000 All-Strain + 292 BBO Daylongs)"
echo "Started: $(date)"
echo "================================================================"

echo ""
echo "=== STAGE 1: Suit Rich ExIt Gen 3 (12,000 deals, 629/78, w=32, dds=10, apf=4, bt=2.0, collapse, rtemp=0.50) ==="
PYTHONPATH=build:python "$PY" -u -m bridge.train_exit \
  --mode suit_rich \
  --ben-deals data/ben_suit_train_1m.bin \
  --eval-ben-deals data/ben_suit_eval_1000.bin \
  --deals 12000 --chunk-deals 1000 --worlds 32 --dds 10 --rex 10 \
  --teacher-fast checkpoints/suit_auc_exit2_fast.bin \
  --teacher-q checkpoints/suit_auc_exit2_q.bin --teacher-qb 0.06 \
  --teacher-belief checkpoints/suit_auc_belief_v2_best.bin --teacher-bt 2.0 \
  --teacher-auction checkpoints/auction_v1.bin --teacher-apf 4 \
  --teacher-collapse --teacher-rtemp 0.50 --teacher-pool 1 \
  --resume-q checkpoints/suit_auc_exit2_q.pt \
  --resume-fast checkpoints/suit_auc_exit2_fast.pt \
  --fast-h1 512 --fast-h2 256 \
  --epochs 16 --batch-size 512 --lr 6.0e-5 --fast-lr 4.0e-4 --kl-weight 0.35 --kl-temp 0.05 \
  --threads 16 --seed 1201 --eval-pairs 400 --out-prefix checkpoints/suit_rich_exit3

echo ""
echo "--- Stage 1 Eval: suit_rich_exit3_fast vs ben_nn_auc (1,000 unseen Suit pairs) ---"
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "fast:checkpoints/suit_rich_exit3_fast.bin" --b "ben_nn_auc" \
  --ben-deals data/ben_suit_eval_1000.bin --deals 1000 --seed 1000 --strain suit --threads 16

echo ""
echo "=== STAGE 2: Suit Rich BeliefNet v3 (2M deals, 629/78 raw-auction+play GRU, bidinfo drop=0.15 noise=0.10) ==="
PYTHONPATH=build:python "$PY" -u -m bridge.train_belief \
  --rich \
  --ben-deals data/ben_suit_train_1m.bin \
  --eval-ben-deals data/ben_suit_eval_1000.bin \
  --actor-fast checkpoints/suit_rich_exit3_fast.pt --actor-h1 512 --actor-h2 256 \
  --actor-lead checkpoints/suit_auc_lead_fast.pt --lead-h1 512 --lead-h2 256 \
  --resume checkpoints/suit_auc_belief_v2_best.pt \
  --episodes 2000000 --envs 1024 --threads 16 \
  --state-hidden 384 --gru-hidden 192 \
  --lr 3.5e-4 --min-lr 1.5e-5 --sample-temp 0.40 \
  --bidinfo-drop 0.15 --bidinfo-noise 0.10 \
  --eval-every 200 --out checkpoints/suit_rich_belief_v3.bin --seed 1202

SUIT_BEL="checkpoints/suit_rich_belief_v3_best.bin"
if [[ ! -f "$SUIT_BEL" ]]; then SUIT_BEL="checkpoints/suit_rich_belief_v3.bin"; fi
echo "Selected Suit Rich BeliefNet v3: $SUIT_BEL"

echo ""
echo "=== STAGE 3: Suit Rich ExIt Gen 4 (12,000 deals, teacher=suit_rich_exit3 + suit_rich_belief_v3) ==="
PYTHONPATH=build:python "$PY" -u -m bridge.train_exit \
  --mode suit_rich \
  --ben-deals data/ben_suit_train_1m.bin \
  --eval-ben-deals data/ben_suit_eval_1000.bin \
  --deals 12000 --chunk-deals 1000 --worlds 32 --dds 10 --rex 10 \
  --teacher-fast checkpoints/suit_rich_exit3_fast.bin \
  --teacher-q checkpoints/suit_rich_exit3_q.bin --teacher-qb 0.06 \
  --teacher-belief "$SUIT_BEL" --teacher-bt 2.0 \
  --teacher-auction checkpoints/auction_v1.bin --teacher-apf 4 \
  --teacher-collapse --teacher-rtemp 0.50 --teacher-pool 1 \
  --resume-q checkpoints/suit_rich_exit3_q.pt \
  --resume-fast checkpoints/suit_rich_exit3_fast.pt \
  --fast-h1 512 --fast-h2 256 \
  --epochs 16 --batch-size 512 --lr 4.0e-5 --fast-lr 3.0e-4 --kl-weight 0.35 --kl-temp 0.05 \
  --threads 16 --seed 1203 --eval-pairs 400 --out-prefix checkpoints/suit_rich_exit4

echo ""
echo "--- Stage 3 Eval: suit_rich_exit4_{q,fast} vs ben_nn_auc (1,000 unseen Suit pairs) ---"
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "qgru:checkpoints/suit_rich_exit4_q.bin" --b "ben_nn_auc" \
  --ben-deals data/ben_suit_eval_1000.bin --deals 1000 --seed 1000 --strain suit --threads 16
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "fast:checkpoints/suit_rich_exit4_fast.bin" --b "ben_nn_auc" \
  --ben-deals data/ben_suit_eval_1000.bin --deals 1000 --seed 1000 --strain suit --threads 16

echo ""
echo "=== STAGE 4: NT Rich DMC 8M -> 16M (629/78 warm-started from nt_auc_dmc8m_best_ben, 24x sym) ==="
PYTHONPATH=build:python "$PY" -u -m bridge.train_dmc \
  --mode nt_rich \
  --ben-deals data/ben_nt_train_500k.bin \
  --eval-ben-deals data/ben_nt_eval_1000.bin \
  --episodes 8000000 --envs 1024 --threads 16 \
  --batch-size 1024 --replay-rounds 4 --mb-per-round 32 \
  --lr 3.5e-5 --min-lr 6.0e-6 --eps-start 0.020 --eps-end 0.005 \
  --train-belief \
  --resume checkpoints/nt_auc_dmc8m_best_ben.pt \
  --resume-belief checkpoints/nt_auc_dmc8m_belief_best_ben.pt \
  --out checkpoints/nt_rich_dmc16m.bin \
  --out-belief checkpoints/nt_rich_dmc16m_belief.bin \
  --eval-every 500 --eval-pairs 200 \
  --eval-ben-every 500 --eval-ben-pairs 250 \
  --eval-threads 16 --seed 1204

NT_Q="checkpoints/nt_rich_dmc16m_best_ben.bin"
NT_Q_PT="checkpoints/nt_rich_dmc16m_best_ben.pt"
if [[ ! -f "$NT_Q" ]]; then
  NT_Q="checkpoints/nt_rich_dmc16m.bin"
  NT_Q_PT="checkpoints/nt_rich_dmc16m.pt"
fi

echo ""
echo "--- Stage 4b: Direct distillation of NT Rich DMC 16M -> nt_rich_dmc16m_fast (629->512->256) ---"
PYTHONPATH=build:python "$PY" -u -m bridge.train_distill \
  --mode nt_rich --ben-deals data/ben_nt_train_500k.bin \
  --teacher "$NT_Q_PT" --out checkpoints/nt_rich_dmc16m_fast.bin \
  --envs 1024 --threads 16 --rounds 32 --epochs 16 --batch-size 2048 \
  --lr 1.0e-3 --temperature 0.05 --eps 0.02 --h1 512 --h2 256 --seed 1205

PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "fast:checkpoints/nt_rich_dmc16m_fast.bin" --b "ben_nn_auc" \
  --ben-deals data/ben_nt_eval_1000.bin --deals 1000 --seed 1000 --strain nt --threads 16

echo ""
echo "=== STAGE 5: NT Rich ExIt Gen 3 (12,000 deals, 629/78, w=32, dds=10, apf=4, bt=1.0, collapse, rtemp=0.50) ==="
PYTHONPATH=build:python "$PY" -u -m bridge.train_exit \
  --mode nt_rich \
  --ben-deals data/ben_nt_train_500k.bin \
  --eval-ben-deals data/ben_nt_eval_1000.bin \
  --deals 12000 --chunk-deals 1000 --worlds 32 --dds 10 --rex 10 \
  --teacher-fast checkpoints/nt_rich_dmc16m_fast.bin \
  --teacher-q "$NT_Q" --teacher-qb 0.06 \
  --teacher-belief checkpoints/nt_auc_belief_v3_best.bin --teacher-bt 1.0 \
  --teacher-auction checkpoints/auction_v1.bin --teacher-apf 4 \
  --teacher-collapse --teacher-rtemp 0.50 --teacher-pool 1 \
  --resume-q "$NT_Q_PT" \
  --resume-fast checkpoints/nt_rich_dmc16m_fast.pt \
  --fast-h1 512 --fast-h2 256 \
  --epochs 16 --batch-size 512 --lr 4.0e-5 --fast-lr 3.0e-4 --kl-weight 0.35 --kl-temp 0.05 \
  --threads 16 --seed 1206 --eval-pairs 400 --out-prefix checkpoints/nt_rich_exit3

echo ""
echo "--- Stage 5 Eval: nt_rich_exit3_{q,fast} vs ben_nn_auc (1,000 unseen NT pairs) ---"
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "qgru:checkpoints/nt_rich_exit3_q.bin" --b "ben_nn_auc" \
  --ben-deals data/ben_nt_eval_1000.bin --deals 1000 --seed 1000 --strain nt --threads 16
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "fast:checkpoints/nt_rich_exit3_fast.bin" --b "ben_nn_auc" \
  --ben-deals data/ben_nt_eval_1000.bin --deals 1000 --seed 1000 --strain nt --threads 16

echo ""
echo "=== STAGE 6: NT Rich BeliefNet v4 (2M deals, 629/78 raw-auction+play GRU, bidinfo drop=0.15 noise=0.10) ==="
PYTHONPATH=build:python "$PY" -u -m bridge.train_belief \
  --rich \
  --ben-deals data/ben_nt_train_500k.bin \
  --eval-ben-deals data/ben_nt_eval_1000.bin \
  --actor-fast checkpoints/nt_rich_exit3_fast.pt --actor-h1 512 --actor-h2 256 \
  --actor-lead checkpoints/nt_auc_lead_fast.pt --lead-h1 512 --lead-h2 256 \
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
echo "=== STAGE 7: Final Unseen Showdown (Rich 629/78 Minimal 2-Comp vs ben_dds_auc & vs Previous 585/66) ==="
NEW_SPEC="shared_auc+search:16:pool=6:dds13:rex13:sfast=checkpoints/suit_rich_exit4_fast.bin:nfast=checkpoints/nt_rich_exit3_fast.bin:sbelief=${SUIT_BEL}:nbelief=${NT_BEL}:bdraw:sbt=2.0:nbt=1.0:bw=0.25:pb=0.04:norace"
OLD_SPEC="shared_auc+search:16:pool=6:dds13:rex13:sfast=checkpoints/suit_auc_exit2_fast.bin:nfast=checkpoints/nt_auc_dmc8m_fast.bin:sbelief=checkpoints/suit_auc_belief_v2_best.bin:nbelief=checkpoints/nt_auc_belief_v3_best.bin:bdraw:sbt=2.0:nbt=1.0:bw=0.25:pb=0.04:norace"

echo "--- 7a. Rich 16w vs ben_dds_auc:16:6 (1,000 unseen All-Strain) ---"
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "$NEW_SPEC" --b "ben_dds_auc:16:6" \
  --ben-deals data/ben_all_eval_1000.bin --deals 1000 --seed 1000 --threads 16

echo "--- 7b. Rich 16w vs Old 585/66 16w (1,000 unseen All-Strain) ---"
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "$NEW_SPEC" --b "$OLD_SPEC" \
  --ben-deals data/ben_all_eval_1000.bin --deals 1000 --seed 1000 --threads 16

echo "--- 7c. Rich 16w vs ben_dds_auc:16:6 (292 unseen BBO Daylongs) ---"
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "$NEW_SPEC" --b "ben_dds_auc:16:6" \
  --pbn data/eval_bbo_unseen.pbn --deals 292 --seed 1000 --threads 16

echo "--- 7d. Rich 16w vs Old 585/66 16w (292 unseen BBO Daylongs) ---"
PYTHONPATH=build:python "$PY" -u tools/opponents/arena.py \
  --a "$NEW_SPEC" --b "$OLD_SPEC" \
  --pbn data/eval_bbo_unseen.pbn --deals 292 --seed 1000 --threads 16

echo ""
echo "================================================================"
echo "Overnight v2 (Rich Raw-Auction 629/78) COMPLETE: $(date)"
echo "================================================================"
