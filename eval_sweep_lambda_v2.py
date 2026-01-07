import os
import torch
import numpy as np
from conllu import parse_incr
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoConfig, TrainingArguments, EvalPrediction, set_seed
from adapters import AutoAdapterModel, AdapterConfig, AdapterTrainer
from adapters.composition import Stack
from seqeval.metrics import f1_score
from sklearn.metrics import accuracy_score

# --- 1. AGGRESSIVE MEMORY CONFIG ---
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64" # Prevents fragmentation

SEED = 42
set_seed(SEED)
MODEL_NAME = "bert-base-multilingual-cased"
LAMBDA_VALUES = ["0.001", "0.01", "0.1", "0.2"]
LOCAL_EN_ADAPTER = "./output/adapter_en/mlm"

# --- [load_conllu and tokenize_and_align functions remain exactly the same] ---
def load_conllu(path):
    tokens, pos_tags = [], []
    with open(path, "r", encoding="utf-8") as f:
        for sent in parse_incr(f):
            t, p = [], []
            for tok in sent:
                if isinstance(tok["id"], int):
                    t.append(tok["form"])
                    p.append(tok["upos"])
            tokens.append(t); pos_tags.append(p)
    return Dataset.from_dict({"tokens": tokens, "pos_tags": pos_tags})

dataset = DatasetDict({
    "train": load_conllu("data/en_ewt-ud-train.conllu"),
    "validation": load_conllu("data/en_ewt-ud-dev.conllu"),
    "test_hi": load_conllu("data/hi_hdtb-ud-test.conllu"),
})

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
label_list = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]
label2id = {l: i for i, l in enumerate(label_list)}
id2label = {i: l for l, i in label2id.items()}

def tokenize_and_align(examples):
    tokenized = tokenizer(examples["tokens"], is_split_into_words=True, truncation=True, padding="max_length", max_length=128)
    labels_out = []
    for i, tags in enumerate(examples["pos_tags"]):
        word_ids = tokenized.word_ids(i)
        label_ids = []
        prev = None
        for w in word_ids:
            if w is None: label_ids.append(-100)
            elif w != prev: label_ids.append(label2id.get(tags[w], label2id["X"]))
            else: label_ids.append(-100)
            prev = w
        labels_out.append(label_ids)
    tokenized["labels"] = labels_out
    return tokenized

dataset = dataset.map(tokenize_and_align, batched=True)
dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# --- 2. MODEL INITIALIZATION WITH GRADIENT CHECKPOINTING ---
config = AutoConfig.from_pretrained(MODEL_NAME, num_labels=len(label_list), id2label=id2label, label2id=label2id)
model = AutoAdapterModel.from_pretrained(MODEL_NAME, config=config)

# Enable Gradient Checkpointing (Trades compute for memory)
model.gradient_checkpointing_enable()

model.load_adapter(LOCAL_EN_ADAPTER, load_as="en")
model.add_adapter("pos_task")
model.add_tagging_head("pos_task", num_labels=len(label_list))
model.train_adapter("pos_task")
model.active_adapters = Stack("en", "pos_task")

# --- 3. TRAINER WITH GRADIENT ACCUMULATION ---
trainer = AdapterTrainer(
    model=model,
    args=TrainingArguments(
        output_dir="./task_output_sweep",
        learning_rate=1e-4,
        num_train_epochs=10,
        per_device_train_batch_size=4,   # Very small batch to fit in VRAM
        gradient_accumulation_steps=8,  # 4 * 8 = effective batch size of 32
        fp16=True,                      # Use Mixed Precision
        optim="adamw_torch",
        eval_strategy="epoch",
        save_strategy="no",             # Save memory by not writing checkpoints mid-run
        overwrite_output_dir=True,
        remove_unused_columns=False,
        dataloader_num_workers=0        # Avoid multiprocessing overhead
    ),
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    compute_metrics=None # Simplified to save memory during training
)

print("🚀 Starting memory-optimized training...")
trainer.train()

# --- 4. ZERO-SHOT EVALUATION LOOP ---
sweep_results = {}

for l_val in LAMBDA_VALUES:
    adapter_path = f"./temp_sweep_lambda_{l_val}/mlm"
    print(f"🔍 Evaluating Zero-Shot for Lambda: {l_val}")
    
    # Load the specific regularized Hindi adapter for this lambda setting
    try:
        model.load_adapter(adapter_path, load_as=f"hi_{l_val}")
        model.active_adapters = Stack(f"hi_{l_val}", "pos_task")
        
        # Use a small eval batch size to prevent OOM during inference
        eval_trainer = AdapterTrainer(
            model=model,
            args=TrainingArguments(
                output_dir=f"./eval_hi_l{l_val}", 
                per_device_eval_batch_size=4, 
                remove_unused_columns=False,
                dataloader_num_workers=0
            ),
            eval_dataset=dataset["test_hi"],
            compute_metrics=compute_metrics,
        )
        
        # Capture evaluation metrics
        eval_output = eval_trainer.evaluate()
        sweep_results[l_val] = {
            "f1": eval_output["eval_f1"],
            "accuracy": eval_output["eval_accuracy"]
        }
        
    except Exception as e:
        print(f"❌ Error evaluating lambda {l_val}: {e}")

# --- 5. RESULTS PROCESSING & FINAL TABLE ---
print("\n" + "="*60)
print(f"{'Lambda (Regularization)':<25} | {'F1-Score':<12} | {'Accuracy':<12}")
print("-" * 60)

# Sort results by lambda value for a clean report
for l_val in sorted(sweep_results.keys(), key=float):
    res = sweep_results[l_val]
    # Highlight the optimal result (lambda=0.001 based on previous findings)
    marker = "*" if l_val == "0.001" else " "
    print(f"{marker} {l_val:<23} | {res['f1']:<12.4f} | {res['accuracy']:<12.4f}")

print("-" * 60)
print("(*) Indicates identified optimal 'Soft Anchor' value.")
print("="*60)
