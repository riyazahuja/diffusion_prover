# Lean4 Theorem Proving Evaluation for Dream

This directory contains evaluation infrastructure for testing Dream diffusion language models on Lean4 theorem proving, specifically the miniF2F benchmark.

## Architecture

The evaluation system uses a two-stage pipeline optimized for efficiency:

1. **Stage 1 (GPU)**: Batch inference - generate k proofs per theorem using the Dream model
2. **Stage 2 (CPU)**: Parallel verification - verify all proofs concurrently using multiple Lean REPL workers

This architecture separates GPU-bound generation from CPU-bound verification, enabling efficient pass@k evaluation.

## Setup

### Prerequisites

1. **miniF2F-lean4 repository** (outside Dream repo):
```bash
cd /home/riyaz
git clone https://github.com/yangky11/miniF2F-lean4.git
cd miniF2F-lean4
lake exe cache get
lake build
```

2. **Lean REPL** (for proof verification):
```bash
cd /home/riyaz/miniF2F-lean4
git clone https://github.com/leanprover-community/repl.git
cd repl
lake build
```

3. **Python dependencies**:
```bash
pip install torch transformers omegaconf tqdm matplotlib seaborn
```

### Dataset

The miniF2F dataset has already been downloaded to `data/minif2f_lean4.jsonl`:
- **Total problems**: 488 (244 validation, 244 test)
- **Format**: JSONL with formal statements, headers, and metadata
- **Lean version**: v4.21.0

## Usage

### Quick Start

Run evaluation on the validation set with default settings (pass@8):

```bash
cd eval
bash eval_dream_lean4.sh
```

### Custom Configurations

**Generate only** (skip verification):
```bash
python eval_lean4.py mode=generate ckpt=Dream-org/Dream-v0-Instruct-7B pass_k=8
```

**Verify only** (using pre-generated proofs):
```bash
python eval_lean4.py mode=verify output_dir=eval_results/lean4_minif2f
```

**Different pass@k values**:
```bash
# pass@1 with temperature=0 (deterministic)
python eval_lean4.py pass_k=1 gen_params.temperature=0.0

# pass@16 with higher diversity
python eval_lean4.py pass_k=16 gen_params.temperature=0.8
```

**Adjust parallelism**:
```bash
# More REPL workers for faster verification
python eval_lean4.py n_workers=64

# Larger GPU batch size
python eval_lean4.py batch_size=16
```

## Configuration Parameters

### Main Parameters
- `mode`: `generate`, `verify`, or `both` (default: `both`)
- `ckpt`: Model checkpoint path (default: `Dream-org/Dream-v0-Instruct-7B`)
- `output_dir`: Results directory (default: `eval_results/lean4_minif2f`)
- `pass_k`: Number of proofs per theorem (default: 8)
- `n_workers`: Parallel REPL workers (default: 32)
- `repl_path`: Path to miniF2F-lean4 root directory (default: `/home/riyaz/miniF2F-lean4`)

### Generation Parameters (`gen_params.*`)
- `diffusion_steps`: Diffusion timesteps (default: 512)
- `max_new_tokens`: Maximum proof length (default: 512)
- `temperature`: Sampling temperature (default: 0.7 for pass@k>1, 0.0 for pass@1)
- `top_p`: Nucleus sampling threshold (default: 0.95)
- `alg`: Remasking algorithm - `entropy`, `maskgit_plus`, `topk_margin` (default: `entropy`)

## Output Files

After running evaluation, the following files are generated in `output_dir`:

1. **`proofs_generated.jsonl`**: All generated proofs (k per theorem)
   - Fields: `id`, `name`, `formal_statement`, `header`, `proof_idx`, `proof`, `raw_output`

2. **`verification_results.jsonl`**: Verification results for each proof
   - Fields: `theorem_id`, `proof_idx`, `verified`, `error_msg`, `has_sorries`, `verification_time`

3. **`report.txt`**: Text summary with metrics and error analysis

4. **`plots/`**: Visualization directory
   - `pass_at_k_curve.png`: Performance across k values
   - `error_distribution.png`: Breakdown of error types
   - `source_breakdown.png`: Performance by problem source (AMC, AIME, IMO, etc.)

## Example Output

```
========================================
EVALUATION SUMMARY
========================================
Model: Dream-org/Dream-v0-Instruct-7B
Total theorems: 244

Pass@k Results:
  pass@1: 12.3% (30/244)
  pass@2: 18.0% (44/244)
  pass@4: 21.7% (53/244)
  pass@8: 24.2% (59/244)
```

## Implementation Details

### Prompt Format

The system uses few-shot prompting with 4 examples:

```
You are an expert in Lean 4 theorem proving. Given a formal theorem statement, provide a complete, correct proof.

### Example 1
Theorem:
theorem example1 (y : ℂ) : 7 * (3 * y + 2) = 21 * y + 14 := sorry

Proof:
by ring

### Example 2
[...]

### Problem
Theorem:
{formal_statement}

Proof:
```

### Proof Parsing

The system extracts proofs from model output using multiple strategies:
1. Markdown code fences with `lean` tag
2. Generic code fences
3. Text after "Proof:" until blank line

### Verification Process

For each proof:
1. Worker initializes Lean REPL subprocess
2. Load header imports (once per worker)
3. Send theorem + proof as JSON command
4. Parse response for errors and `sorry` statements
5. Return verification result

### pass@k Computation

For each theorem with k generated proofs:
- **pass@k**: Fraction of theorems with ≥1 correct proof among first k attempts
- Computed cumulatively for k=1, 2, ..., pass_k

## Performance Optimization

**GPU Efficiency**:
- Batch multiple theorems together during generation
- Use appropriate batch_size based on GPU memory

**CPU Efficiency**:
- Parallelize verification across n_workers
- Each worker handles ~244*k/n_workers proofs
- Headers loaded once per worker

**Typical Runtime** (k=8, n_workers=32):
- Generation: ~5-15 minutes (GPU-bound)
- Verification: ~10-30 minutes (CPU-bound)
- Total: ~15-45 minutes

## Troubleshooting

**REPL path not found**:
- Ensure miniF2F-lean4 and repl are built
- Check `repl_path` configuration

**Verification timeouts**:
- Increase `verification_timeout` parameter
- Reduce `n_workers` if CPU-bound

**OOM errors during generation**:
- Reduce `batch_size`
- Reduce `max_new_tokens`

**Low pass@k rates**:
- Increase `temperature` for more diversity
- Increase `pass_k` for more attempts
- Tune `gen_params.alg` (try different remasking strategies)

## Files

- **`lean4_verifier.py`**: Lean REPL wrapper and parallel verification
- **`eval_lean4.py`**: Main evaluation orchestrator
- **`eval_dream_lean4.sh`**: Convenience run script
- **`data/minif2f_lean4.jsonl`**: miniF2F dataset

## Citation

If you use this evaluation framework, please cite:

```bibtex
@article{ye2025dream,
  title={Dream 7B: Diffusion Large Language Models},
  author={Ye, Jiacheng and Xie, Zhihui and Zheng, Lin and Gao, Jiahui and Wu, Zirui and Jiang, Xin and Li, Zhenguo and Kong, Lingpeng},
  journal={arXiv preprint arXiv:2508.15487},
  year={2025}
}

@article{zheng2022minif2f,
  title={MiniF2F: a cross-system benchmark for formal Olympiad-level mathematics},
  author={Zheng, Kunhao and Han, Jesse Michael and Polu, Stanislas},
  journal={arXiv preprint arXiv:2109.00110},
  year={2021}
}
```
