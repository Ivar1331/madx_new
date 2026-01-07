#!/bin/bash

# --- 1. CLEAN UP ZOMBIE PROCESSES ---
echo "🧹 Cleaning up GPU 5 to ensure fresh training environment..."
fuser -k /dev/nvidia5
sleep 2

# --- 2. DEFINE LAMBDA VALUES ---
# Swapping 0.5 for 0.1 and 0.2 as requested
LAMBDAS=(0.001 0.01 0.1 0.2)
HINDI_ANCHOR="./output/adapter_hi_reg/mlm"

echo "🚀 Starting Lambda Sweep for 10 Epochs..."

# Initialize Results File
echo "Lambda,F1,Accuracy" > lambda_sweep_results_v2.csv

for val in "${LAMBDAS[@]}"
do
    echo "------------------------------------------------"
    echo "🧪 Running Experiment with Lambda = $val"
    echo "------------------------------------------------"
    
    # Run MLM Training
    export CUDA_VISIBLE_DEVICES=5
    python run_mlm_reg.py \
        --model_name_or_path bert-base-multilingual-cased \
        --train_file data/hi_hdtb-ud-train.txt \
        --validation_file data/hi_hdtb-ud-dev.txt \
        --do_train --do_eval \
        --num_train_epochs 10 \
        --learning_rate 1e-4 \
        --train_adapter \
        --adapter_config "pfeiffer+inv" \
        --load_adapter $HINDI_ANCHOR \
        --reg_lambda $val \
        --output_dir "./temp_sweep_lambda_$val" \
        --overwrite_output_dir > "logs_sweep_$val.txt" 2>&1

    # Extract results from the log (Assuming log prints 'Final F1 for HI: X')
    # You can manually check logs or use a grep command here
    echo "✅ Completed Lambda $val. Check logs_sweep_$val.txt for metrics."
done

echo "🏁 All sweep experiments complete."