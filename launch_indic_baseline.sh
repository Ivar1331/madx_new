#!/bin/bash

# Clean up GPUs
echo "🧹 Cleaning GPUs 5 and 6..."
fuser -k /dev/nvidia5
fuser -k /dev/nvidia6
sleep 2

echo "🚀 Launching INDIC BASELINE (Tamil on GPU 5, Marathi on GPU 6)..."

# TAMIL BASELINE
export CUDA_VISIBLE_DEVICES=5
nohup python run_mlm_reg.py \
    --model_name_or_path bert-base-multilingual-cased \
    --train_file data/tamil/train_ta.txt \
    --validation_file data/tamil/dev_ta.txt \
    --do_train --do_eval \
    --num_train_epochs 10 \
    --learning_rate 1e-4 \
    --train_adapter \
    --adapter_config "pfeiffer+inv" \
    --reg_lambda 0.0 \
    --seed 42 \
    --output_dir ./output/adapter_ta_baseline \
    --overwrite_output_dir > logs_ta_baseline.txt 2>&1 &

# MARATHI BASELINE
export CUDA_VISIBLE_DEVICES=6
nohup python run_mlm_reg.py \
    --model_name_or_path bert-base-multilingual-cased \
    --train_file data/marathi/train_mr.txt \
    --validation_file data/marathi/dev_mr.txt \
    --do_train --do_eval \
    --num_train_epochs 10 \
    --learning_rate 1e-4 \
    --train_adapter \
    --adapter_config "pfeiffer+inv" \
    --reg_lambda 0.0 \
    --seed 42 \
    --output_dir ./output/adapter_mr_baseline \
    --overwrite_output_dir > logs_mr_baseline.txt 2>&1 &

wait
echo "✅ Baseline Indic Adapters Complete."