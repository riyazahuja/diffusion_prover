# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Dream is a 7B diffusion large language model (dLLM) that achieves competitive performance with autoregressive models of similar size. Unlike traditional autoregressive LLMs that generate tokens left-to-right, Dream uses a diffusion-based approach where tokens are iteratively refined from masked states.

## Key Architecture

### Diffusion Generation Process

The core innovation is in `model.diffusion_generate()` which replaces traditional autoregressive generation:

- **Masked Diffusion**: Tokens start as `[MASK]` and are iteratively demasked over multiple diffusion steps
- **Non-sequential Generation**: Tokens can be generated in any order based on confidence scores
- **Remasking Strategies** (`alg` parameter):
  - `origin`: Purely random token generation order
  - `maskgit_plus`: Based on top-1 confidence
  - `topk_margin`: Based on margin confidence (top1 - top2)
  - `entropy`: Based on entropy of token distribution (recommended)

### Core Components

1. **src/diffllm/gen_utils.py**: Diffusion sampling utilities
   - `q_sample()`: Forward diffusion process (adds masks)
   - `sample_tokens()`: Samples tokens with confidence estimation
   - Supports margin confidence and entropy-based confidence

2. **src/trainer/fsdp_sft_trainer.py**: FSDP-based training implementation
   - Uses context-adaptive reweighting (`cart`) for diffusion loss
   - Supports LoRA fine-tuning, gradient checkpointing, sequence parallelism
   - Custom collate functions with per-batch cutoff strategies

3. **src/trainer/sft_dataset.py**: Dataset handling
   - Processes chat-formatted data (prompt/response pairs)
   - Applies tokenizer's chat template
   - Supports tokenized and non-tokenized datasets

## Development Commands

### Inference

**Basic completion** (single turn):
```bash
python demo_completion.py
```

**Multi-turn chat**:
```bash
python demo_multiturn_chat.py
```

**Batch completion**:
```bash
python demo_batch_completion.py
```

**Token-level control** (with hooks):
```bash
python demo_token_control.py
```

**Gradio web demo** (basic):
```bash
pip install gradio
python app.py
```

**Enhanced Gradio demo with Lean4 verification**:
```bash
python app_lean.py  # Includes theorem proving interface + miniF2F browser
```
See `APP_LEAN_README.md` for full documentation of the enhanced app.

### Training

**Fine-tune on custom dataset** (8 GPUs):
```bash
bash examples/run_sft_tulu3.sh 8 output_dir
```

Training uses Hydra configs from `src/trainer/config/sft_trainer.yaml`. Key parameters:
- `diffusion.time_reweighting`: Set to `cart` for context-adaptive reweighting
- `data.train_files` / `data.val_files`: Paths to parquet files
- `data.prompt_key` / `data.response_key`: Column names in parquet
- `model.partial_pretrain`: Base model checkpoint path
- `trainer.total_epochs`: Number of training epochs

The trainer supports checkpoint resumption via `trainer.resume_training=True` and `trainer.resume_path`.

### Evaluation

**Navigate to eval directory first**:
```bash
cd eval
```

**Likelihood-based tasks** (MMLU, ARC, HellaSwag, etc.):
```bash
bash eval_dream_mc.sh
```
Tasks: mmlu, arc_easy, arc_challenge, hellaswag, piqa, gpqa_main_n_shot, winogrande, race

**Generation tasks** (HumanEval, GSM8K, MBPP, MATH, BBH):
```bash
bash eval_dream_gen.sh
```
Tasks: humaneval, gsm8k_cot, mbpp, minerva_math, bbh

**Important for HumanEval**: Run postprocessing after evaluation:
```bash
python postprocess_code.py evals_results/humaneval-ns0/samples_*.jsonl
```

**Planning tasks** (Countdown, Sudoku, Trip Planning):
```bash
bash eval_dream_gen_planning.sh
```

All evaluation uses the `lm-evaluation-harness` framework with a custom Dream model integration.

## Model Parameters

When calling `model.diffusion_generate()`:

- `max_new_tokens`: Maximum tokens to generate (context limit is 2048 total)
- `steps`: Diffusion timesteps (fewer = faster but coarser; typically equals max_new_tokens)
- `temperature`: 0.0 for deterministic, higher for diversity (0.0-0.2 for math/code, higher for chat)
- `top_p` / `top_k`: Sampling constraints (default: top_p=0.95, top_k=None)
- `alg`: Remasking strategy (`entropy` recommended over `origin`)
- `alg_temp`: Randomness in confidence-based remasking
- `generation_tokens_hook_func`: Custom hook for token-level control at each step
- `output_history`: Return intermediate states for visualization

## Training Architecture Details

### Diffusion Loss Computation

The training loss in `fsdp_sft_trainer.py:_compute_loss_and_backward()`:

1. **Forward diffusion**: Apply `q_sample()` to randomly mask tokens based on timestep `t`
2. **Model forward**: Predict original tokens from masked input
3. **Loss calculation**: Cross-entropy on masked positions only
4. **Token reweighting** (optional): Focal loss with `alpha` and `gamma`
5. **Time reweighting**:
   - `original`: 1/t weighting
   - `linear`: 1-t weighting
   - `cart`: Context-adaptive reweighting using geometric distribution

### Data Collation

`OptimizedCollateFunction` preprocesses batches:
- `perbatch_cutoff`: Dynamically truncates sequences per batch
  - `random`: Random cutoff length
  - `random_with_input_pad`: Pads prompts to max, truncates responses
- `resp_cutoff_ratio`: Probability of response truncation for robustness

## Dependencies

- `transformers==4.46.2` (required for SdpaAttention)
- `torch==2.5.1` (required for scaled_dot_product_attention)
- Minimum 20GB GPU memory for inference
- For evaluation: Install lm-evaluation-harness from https://github.com/EleutherAI/lm-evaluation-harness
- For training: Requires FSDP/distributed setup (verl library dependencies)

## Model Variants

- **Dream-v0-Base-7B**: Base model trained on pre-training data
- **Dream-v0-Instruct-7B**: Instruction-tuned variant (recommended for most tasks)

Use `trust_remote_code=True` when loading models as they use custom modeling code.

## Lean4 Theorem Proving Evaluation

**New capability**: Efficient evaluation on miniF2F Lean4 benchmark with pass@k support.

**Setup** (one-time):
```bash
# 1. Clone and build miniF2F-lean4 (outside Dream repo)
cd /home/riyaz
git clone https://github.com/yangky11/miniF2F-lean4.git
cd miniF2F-lean4 && lake exe cache get && lake build

# 2. Build Lean REPL for verification
git clone https://github.com/leanprover-community/repl.git
cd repl && lake build
```

**Run evaluation**:
```bash
cd eval
bash eval_dream_lean4.sh  # pass@8 on 244 validation problems
```

**Architecture**:
- Two-stage pipeline: GPU batch generation → CPU parallel verification
- Generates k proofs per theorem (configurable)
- Verifies all proofs in parallel using multiple REPL workers (default: 32)
- Produces detailed reports with pass@k metrics, error analysis, and plots

**Key files**:
- `eval/lean4_verifier.py`: REPL wrapper for parallel verification
- `eval/eval_lean4.py`: Main orchestrator with generation and reporting
- `eval/eval_dream_lean4.sh`: Convenience script
- `eval/LEAN4_README.md`: Detailed documentation

**Configuration**:
- `pass_k=8`: Generate 8 proofs per theorem (use temperature>0 for diversity)
- `n_workers=32`: Number of parallel REPL processes
- `gen_params.temperature=0.7`: Sampling temperature (0.0 for deterministic)
- `gen_params.alg=entropy`: Remasking strategy

## Enhanced Gradio App with Lean4 Support

**Location**: `app_lean.py` (see `APP_LEAN_README.md` for full docs)

An interactive web interface combining Dream's diffusion generation with Lean4 theorem proving.

**Key Features**:
- **Dual-tab interface**:
  - Tab 1: Chat with real-time diffusion visualization + automatic proof verification
  - Tab 2: Browse 244 miniF2F problems, load into chat with one click
- **Automatic Lean code extraction**: Detects and extracts Lean code from responses
- **Real-time verification**: Uses Lean REPL to verify proofs with instant feedback
- **Status badges**: ✅ VERIFIED, ❌ FAILED, ⚠️ INCOMPLETE with error details
- **Enhanced UI**: Modern design with accordions, better spacing, syntax highlighting

**Usage**:
```bash
python app_lean.py
```

Then:
1. Browse problems in "Lean4 Problems" tab
2. Load problem into chat
3. Enable "Lean4 Verification" toggle
4. Generate proof → automatic verification with results

**Architecture**:
- Reuses `eval/lean4_verifier.py` for REPL communication
- Loads miniF2F dataset from `eval/data/minif2f_lean4.jsonl`
- Single REPL instance per session (efficient reuse)
- Smart code extraction (handles ```lean blocks and raw code)

## Important Notes

- The diffusion approach means generation is non-autoregressive - tokens appear in order based on confidence, not position
- Lower temperature (0.0-0.2) is critical for reasoning tasks (math, code)
- The `entropy` algorithm generally outperforms `origin` for structured outputs
- For code generation, use `escape_until=true` model arg in evaluation
- Training requires careful setup of data in parquet format with prompt/response columns
- **For Lean4 theorem proving**: Use temperature>0 for pass@k>1 to get diverse proofs; parallel verification is highly efficient
