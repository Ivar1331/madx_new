#!/bin/bash

# --- 1. CLEANUP PREVIOUS RUNS ---
echo "🧹 Cleaning up GPU 6 and temporary directories..."
fuser -k /dev/nvidia6
rm -rf ./temp_sweep_lambda_*

# --- 2. TRAIN HINDI ADAPTERS WITH VARIABLE LAMBDA ---
# Based on your requested settings and lambda sweep requirements
LAMBDAS=(0.001 0.01 0.1 0.2)
export CUDA_VISIBLE_DEVICES=6

for val in "${LAMBDAS[@]}"
do
    echo "------------------------------------------------"
    echo "🧪 Training Hindi Adapter: Lambda = $val"
    echo "------------------------------------------------"
    
    python run_mlm_reg.py \
        --model_name_or_path bert-base-multilingual-cased \
        --train_file data/hi_hdtb-ud-train.txt \
        --validation_file data/hi_hdtb-ud-dev.txt \
        --per_device_train_batch_size 8 \
        --per_device_eval_batch_size 2 \
        --do_train \
        --do_eval \
        --num_train_epochs 10 \
        --learning_rate 1e-4 \
        --train_adapter \
        --adapter_config "pfeiffer+inv" \
        --reg_lambda $val \
        --output_dir "./temp_sweep_lambda_$val" \
        --overwrite_output_dir
done

# --- 3. AUTOMATED ZERO-SHOT EVALUATION ---
echo "🚀 Starting Zero-Shot Evaluation Pipeline..."
python eval_sweep_lambda_v2.py

# --- 4. DISK SPACE CLEANUP ---
echo "💾 Deleting trained sweep adapters to save space..."
for val in "${LAMBDAS[@]}"
do
    # Delete only the model/adapter weights, keeping the logs
    rm -rf "./temp_sweep_lambda_$val/mlm"
    echo "Removed adapter weights for Lambda $val"
done

echo "✅ Pipeline Complete."