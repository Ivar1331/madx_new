#!/bin/bash

# Clean up GPUs
fuser -k /dev/nvidia5
fuser -k /dev/nvidia6
sleep 2

# Path to your regularized Hindi adapter (the anchor)
HINDI_ANCHOR="./output/adapter_hi_reg/mlm"

echo "🚀 Launching INDIC REGULARIZED (Lambda=0.1, Anchor=Hindi)..."

# TAMIL REGULARIZED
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
    --load_adapter $HINDI_ANCHOR \
    --reg_lambda 0.1 \
    --seed 42 \
    --output_dir ./output/adapter_ta_reg \
    --overwrite_output_dir > logs_ta_reg.txt 2>&1 &

# MARATHI REGULARIZED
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
    --load_adapter $HINDI_ANCHOR \
    --reg_lambda 0.1 \
    --seed 42 \
    --output_dir ./output/adapter_mr_reg \
    --overwrite_output_dir > logs_mr_reg.txt 2>&1 &

wait
echo "✅ Regularized Indic Adapters Complete."