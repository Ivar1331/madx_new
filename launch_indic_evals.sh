#!/bin/bash

# --- 1. CLEAN UP ZOMBIE PROCESSES ---
echo "🧹 Cleaning up GPU 5 and 6 before evaluation..."
fuser -k /dev/nvidia5
fuser -k /dev/nvidia6
sleep 2

# --- 2. LAUNCH EVALUATIONS ---
echo "🚀 Launching Tamil/Marathi evaluations..."

# Run Baseline on GPU 5
# Source: Hindi Pivot -> Targets: Tamil/Marathi Baseline
export CUDA_VISIBLE_DEVICES=5
export NCCL_P2P_DISABLE=1
nohup python eval_indic_baseline.py > logs_indic_eval_baseline.txt 2>&1 &

# Run Regularized on GPU 6
# Source: Hindi Pivot -> Targets: Tamil/Marathi Regularized (Lambda=0.1)
export CUDA_VISIBLE_DEVICES=6
export NCCL_P2P_DISABLE=1
nohup python eval_indic_reg.py > logs_indic_eval_reg.txt 2>&1 &

echo "⏳ Evaluations are running in the background."
echo "   Monitor Baseline: tail -f logs_indic_eval_baseline.txt"
echo "   Monitor Regularized: tail -f logs_indic_eval_reg.txt"

# Wait for both to finish
wait

echo "✅ ALL INDIC EVALUATIONS COMPLETE."