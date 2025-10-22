#!/bin/bash

# Lean4 theorem proving evaluation script for Dream models
# Evaluates on miniF2F validation set with pass@k

set -e  # Exit on error

# Configuration
MODEL="Dream-org/Dream-v0-Instruct-7B"
OUTPUT_DIR="eval_results/lean4_minif2f"
REPL_PATH="/home/riyaz/miniF2F-lean4"
DATA_PATH="Dream/eval/data/minif2f_lean4.jsonl"

# Evaluation parameters
PASS_K=1          # Generate 4 proofs per theorem
N_WORKERS=32      # Number of parallel REPL workers
BATCH_SIZE=48     # Batch size per GPU (with 2 GPUs, total throughput = 96 problems/batch)
N_FEW_SHOT=1      # Number of few-shot examples

# Generation parameters
DIFFUSION_STEPS=16
MAX_NEW_TOKENS=64
TEMPERATURE=0.7   # Use >0 for diversity when k>1
TOP_P=0.95
ALG="entropy"
ALG_TEMP=0.0

# Check if REPL path exists
if [ ! -d "$REPL_PATH" ]; then
    echo "Error: REPL path not found: $REPL_PATH"
    echo "Please set up miniF2F-lean4 and build the REPL first:"
    echo "  cd /home/riyaz"
    echo "  git clone https://github.com/yangky11/miniF2F-lean4.git"
    echo "  cd miniF2F-lean4"
    echo "  lake exe cache get && lake build"
    echo "  git clone https://github.com/leanprover-community/repl.git"
    echo "  cd repl && lake build"
    exit 1
fi

# Check if data exists
if [ ! -f "$DATA_PATH" ]; then
    echo "Error: miniF2F data not found: $DATA_PATH"
    echo "Downloading dataset..."
    mkdir -p "$(dirname $DATA_PATH)"
    wget -O "$DATA_PATH" https://raw.githubusercontent.com/yangky11/miniF2F-lean4/main/minif2f_lean4.jsonl
fi

# Print configuration
echo "========================================"
echo "Dream Lean4 Evaluation (Multi-GPU)"
echo "========================================"
echo "Model:           $MODEL"
echo "Output dir:      $OUTPUT_DIR"
echo "pass@k:          $PASS_K"
echo "Workers:         $N_WORKERS"
echo "Batch size:      $BATCH_SIZE"
echo "GPUs:            2 (data parallel)"
echo "========================================"

# Run evaluation with accelerate (multi-GPU)
accelerate launch --num_processes=2 --multi_gpu eval_lean4.py \
    mode=both \
    ckpt="$MODEL" \
    output_dir="$OUTPUT_DIR" \
    pass_k=$PASS_K \
    n_workers=$N_WORKERS \
    repl_path="$REPL_PATH" \
    data_path="$DATA_PATH" \
    batch_size=$BATCH_SIZE \
    n_few_shot=$N_FEW_SHOT \
    gen_params.diffusion_steps=$DIFFUSION_STEPS \
    gen_params.max_new_tokens=$MAX_NEW_TOKENS \
    gen_params.temperature=$TEMPERATURE \
    gen_params.top_p=$TOP_P \
    gen_params.alg="$ALG" \
    gen_params.alg_temp=$ALG_TEMP

echo ""
echo "========================================"
echo "Evaluation complete!"
echo "Results saved to: $OUTPUT_DIR"
echo "========================================"
