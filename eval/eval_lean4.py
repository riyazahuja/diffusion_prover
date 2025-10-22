"""
Lean4 theorem proving evaluation for Dream diffusion language models.
Evaluates on miniF2F benchmark with pass@k support and parallel verification.
"""

import json
import os
import re
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict, field
from collections import defaultdict
from datetime import timedelta

import torch
import numpy as np
from tqdm import tqdm
from omegaconf import OmegaConf
from transformers import AutoModel, AutoTokenizer
from accelerate import Accelerator, InitProcessGroupKwargs

from lean4_verifier import verify_proofs_parallel, VerificationResult


@dataclass
class GenerationConfig:
    """Configuration for proof generation."""

    diffusion_steps: int = 512
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: Optional[int] = None
    alg: str = "entropy"
    alg_temp: float = 0.0


@dataclass
class EvalConfig:
    """Main evaluation configuration."""

    mode: str = "both"  # 'generate', 'verify', or 'both'
    ckpt: str = "Dream-org/Dream-v0-Instruct-7B"
    output_dir: str = "eval_results/lean4_minif2f"
    pass_k: int = 8
    n_workers: int = 32
    repl_path: str = "/home/riyaz/miniF2F-lean4"
    data_path: str = "data/minif2f_lean4.jsonl"
    batch_size: int = 8
    n_few_shot: int = 4
    verification_timeout: float = 30.0
    seed: int = 42
    gen_params: GenerationConfig = field(default_factory=GenerationConfig)


class LeanEvaluator:
    """Main evaluator for Lean4 theorem proving with Dream models."""

    def __init__(self, config: EvalConfig):
        """
        Initialize evaluator.

        Args:
            config: Evaluation configuration
        """
        self.config = config

        # Initialize accelerator for multi-GPU support
        accelerator_kwargs = InitProcessGroupKwargs(timeout=timedelta(weeks=52))
        self.accelerator = Accelerator(kwargs_handlers=[accelerator_kwargs])

        # Set device based on accelerator
        if self.accelerator.num_processes > 1:
            self.device = self.accelerator.device
            self.rank = self.accelerator.local_process_index
            self.world_size = self.accelerator.num_processes
            if self.rank == 0:
                print(f"Using {self.world_size} GPUs with data parallelism")
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.rank = 0
            self.world_size = 1

        # Create output directory (only on main process)
        if self.rank == 0:
            Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)

        # Load dataset
        self.dataset = self._load_dataset()
        if self.rank == 0:
            print(f"Loaded {len(self.dataset)} problems from validation set")

        # Select few-shot examples
        self.few_shot_examples = self._select_few_shot_examples()

        # Load model only if generating
        self.model = None
        self.tokenizer = None
        if config.mode in ["generate", "both"]:
            self._load_model()

    def _load_dataset(self) -> List[Dict]:
        """Load miniF2F dataset and filter validation split."""
        with open(self.config.data_path, "r") as f:
            data = [json.loads(line) for line in f]

        # Filter validation split
        validation_data = [item for item in data if item.get("split") == "valid"]

        return validation_data

    def _select_few_shot_examples(self) -> List[Dict]:
        """Select few-shot examples from the dataset."""
        # For few-shot, we could use problems from the training split
        # For simplicity, let's use validation problems with known simple proofs
        # In practice, you'd want to curate or use training split

        # Example simple proofs that often work
        examples = [
            {
                "formal_statement": "theorem example1 (y : ℂ) : 7 * (3 * y + 2) = 21 * y + 14 := sorry",
                "proof": "by ring",
            },
            {
                "formal_statement": "theorem example2 (n : ℕ) : n + 0 = n := sorry",
                "proof": "by simp",
            },
            {
                "formal_statement": "theorem example3 (a b : ℕ) : a + b = b + a := sorry",
                "proof": "by ring",
            },
            {
                "formal_statement": "theorem example4 : 2 + 2 = 4 := sorry",
                "proof": "by norm_num",
            },
        ]

        return examples[: self.config.n_few_shot] if self.config.n_few_shot > 0 else []

    def _load_model(self):
        """Load Dream model and tokenizer."""
        if self.rank == 0:
            print(f"Loading model: {self.config.ckpt}")

        self.model = AutoModel.from_pretrained(
            self.config.ckpt, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).eval()

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.ckpt, trust_remote_code=True
        )

        # Move model to device (each rank gets its own GPU)
        self.model = self.model.to(self.device)

        if self.rank == 0:
            print(f"Model loaded on {self.device}")

    def _create_prompt(self, theorem_data: Dict) -> str:
        """
        Create few-shot prompt for proof generation.

        Args:
            theorem_data: Dictionary with theorem information

        Returns:
            Formatted prompt string
        """
        # System message
        system_msg = "You are an expert in Lean 4 theorem proving. Given a formal theorem statement, provide a complete, correct proof."

        # Few-shot examples
        examples_text = []
        for i, ex in enumerate(self.few_shot_examples, 1):
            ex_text = f"### Example {i}\nTheorem:\n{ex['formal_statement']}\n\nProof:\n{ex['proof']}"
            examples_text.append(ex_text)

        # Current problem
        problem_text = (
            f"### Problem\nTheorem:\n{theorem_data['formal_statement']}\n\nProof:"
        )

        # Combine all parts
        full_prompt = (
            f"{system_msg}\n\n" + "\n\n".join(examples_text) + f"\n\n{problem_text}"
        )

        return full_prompt

    def _parse_proof_from_response(self, response: str) -> str:
        """
        Extract proof code from model response.

        Args:
            response: Raw model output

        Returns:
            Extracted proof code
        """
        # Try to extract from markdown code fence
        code_fence_match = re.search(r"```lean\s*(.*?)\s*```", response, re.DOTALL)
        if code_fence_match:
            return code_fence_match.group(1).strip()

        # Try to extract from code fence without language
        code_fence_match = re.search(r"```\s*(.*?)\s*```", response, re.DOTALL)
        if code_fence_match:
            return code_fence_match.group(1).strip()

        # Otherwise, take first line or until blank line
        lines = response.strip().split("\n")
        proof_lines = []
        for line in lines:
            if line.strip() == "":
                break
            proof_lines.append(line)

        return "\n".join(proof_lines).strip()

    def generate_proofs_batch(self) -> str:
        """
        Generate proofs for all theorems using batch inference.
        Supports multi-GPU data parallelism via accelerate.

        Returns:
            Path to generated proofs file
        """
        output_file = os.path.join(self.config.output_dir, "proofs_generated.jsonl")

        if self.rank == 0:
            print(f"\n=== Generating {self.config.pass_k} proof(s) per theorem ===")
            print(f"Total problems: {len(self.dataset)}")
            print(f"Total proofs to generate: {len(self.dataset) * self.config.pass_k}")
            if self.world_size > 1:
                print(f"Using {self.world_size} GPUs for generation")

        # Split dataset across GPUs
        if self.world_size > 1:
            # Each GPU processes a subset
            dataset_split = [
                self.dataset[i :: self.world_size] for i in range(self.world_size)
            ]
            my_dataset = dataset_split[self.rank]
            if self.rank == 0:
                print(f"Each GPU will process ~{len(my_dataset)} problems")
        else:
            my_dataset = self.dataset

        all_generated = []

        # Process in batches (with progress bar on rank 0 only)
        pbar_iterator = range(0, len(my_dataset), self.config.batch_size)
        if self.rank == 0:
            pbar_iterator = tqdm(pbar_iterator, desc="Generating proofs")

        for batch_start in pbar_iterator:
            batch_data = my_dataset[batch_start : batch_start + self.config.batch_size]

            # Create prompts for this batch
            batch_prompts = [self._create_prompt(item) for item in batch_data]

            # Generate k proofs for each prompt
            for k_idx in range(self.config.pass_k):
                # Set seed for reproducibility with diversity (same across GPUs for same k)
                torch.manual_seed(self.config.seed + k_idx)
                random.seed(self.config.seed + k_idx)

                # Tokenize batch
                inputs = self.tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    padding_side="left",
                    truncation=True,
                    max_length=2048 - self.config.gen_params.max_new_tokens,
                ).to(self.device)

                # Generate
                with torch.no_grad():
                    outputs = self.model.diffusion_generate(
                        inputs.input_ids,
                        attention_mask=inputs.attention_mask,
                        max_new_tokens=self.config.gen_params.max_new_tokens,
                        output_history=False,
                        return_dict_in_generate=True,
                        steps=self.config.gen_params.diffusion_steps,
                        temperature=self.config.gen_params.temperature,
                        top_p=self.config.gen_params.top_p,
                        top_k=self.config.gen_params.top_k,
                        alg=self.config.gen_params.alg,
                        alg_temp=self.config.gen_params.alg_temp,
                    )

                # Decode responses
                generated_texts = [
                    self.tokenizer.decode(
                        output_ids[len(input_ids) :].tolist(), skip_special_tokens=True
                    )
                    for input_ids, output_ids in zip(
                        inputs.input_ids, outputs.sequences
                    )
                ]

                # Parse proofs and save
                for theorem_data, generated_text in zip(batch_data, generated_texts):
                    proof_code = self._parse_proof_from_response(generated_text)

                    all_generated.append(
                        {
                            "id": theorem_data["id"],
                            "name": theorem_data["name"],
                            "formal_statement": theorem_data["formal_statement"],
                            "header": theorem_data["header"],
                            "proof_idx": k_idx,
                            "proof": proof_code,
                            "raw_output": generated_text,
                        }
                    )

        # Gather results from all GPUs
        if self.world_size > 1:
            # Gather all generated proofs to rank 0
            all_generated_gathered = [None] * self.world_size
            torch.distributed.all_gather_object(all_generated_gathered, all_generated)

            if self.rank == 0:
                # Flatten the gathered results
                all_generated = [
                    item for sublist in all_generated_gathered for item in sublist
                ]

        # Save all generated proofs (only on rank 0)
        if self.rank == 0:
            with open(output_file, "w") as f:
                for item in all_generated:
                    f.write(json.dumps(item) + "\n")

            print(f"\nGenerated proofs saved to: {output_file}")

        # Synchronize all processes before continuing
        if self.world_size > 1:
            self.accelerator.wait_for_everyone()

        return output_file

    def verify_proofs_parallel(
        self, proofs_file: Optional[str] = None
    ) -> List[VerificationResult]:
        """
        Verify generated proofs in parallel using multiple REPL workers.
        Only runs on rank 0 in multi-GPU mode.

        Args:
            proofs_file: Path to generated proofs file (default: auto-detect)

        Returns:
            List of verification results
        """
        # Only rank 0 should verify (proofs are already gathered there)
        if self.rank != 0:
            return []

        if proofs_file is None:
            proofs_file = os.path.join(self.config.output_dir, "proofs_generated.jsonl")

        # Load generated proofs
        with open(proofs_file, "r") as f:
            proofs = [json.loads(line) for line in f]

        print(f"\n=== Verifying {len(proofs)} proofs in parallel ===")
        print(f"Workers: {self.config.n_workers}")
        print(f"Timeout per proof: {self.config.verification_timeout}s")

        # Verify in parallel with progress bar
        print("Starting parallel verification...")
        results = verify_proofs_parallel(
            proofs=proofs,
            project_path=self.config.repl_path,  # repl_path now refers to project path (miniF2F-lean4)
            n_workers=self.config.n_workers,
            timeout=self.config.verification_timeout,
        )

        # Save verification results
        results_file = os.path.join(
            self.config.output_dir, "verification_results.jsonl"
        )
        with open(results_file, "w") as f:
            for result in results:
                f.write(json.dumps(asdict(result)) + "\n")

        print(f"\nVerification results saved to: {results_file}")
        return results

    def compute_metrics(self, results: List[VerificationResult]) -> Dict:
        """
        Compute evaluation metrics including pass@k.
        Only runs on rank 0.

        Args:
            results: List of verification results

        Returns:
            Dictionary of metrics
        """
        # Skip on non-main ranks
        if self.rank != 0 or not results:
            return {}

        # Group results by theorem
        theorem_results = defaultdict(list)
        for result in results:
            theorem_results[result.theorem_id].append(result)

        # Compute pass@k for different k values
        pass_at_k = {}
        for k in range(1, self.config.pass_k + 1):
            n_solved = 0
            for theorem_id, theorem_proofs in theorem_results.items():
                # Check if any of the first k proofs succeeded
                if any(p.verified for p in theorem_proofs[:k]):
                    n_solved += 1
            pass_at_k[f"pass@{k}"] = n_solved / len(theorem_results)

        # Error analysis
        error_types = defaultdict(int)
        for result in results:
            if not result.verified:
                if result.has_sorries:
                    error_types["incomplete_proof"] += 1
                elif result.error_msg and "timeout" in result.error_msg.lower():
                    error_types["timeout"] += 1
                elif result.error_msg and "type" in result.error_msg.lower():
                    error_types["type_error"] += 1
                elif result.error_msg and (
                    "syntax" in result.error_msg.lower()
                    or "parse" in result.error_msg.lower()
                ):
                    error_types["syntax_error"] += 1
                else:
                    error_types["other_error"] += 1

        # Breakdown by problem source (extract from ID)
        source_stats = defaultdict(lambda: {"total": 0, "solved": 0})
        for theorem_id, theorem_proofs in theorem_results.items():
            # Extract source from ID (e.g., amc12a_2019_p21 -> amc)
            source = theorem_id.split("_")[0] if "_" in theorem_id else "unknown"
            source_stats[source]["total"] += 1
            if any(p.verified for p in theorem_proofs):
                source_stats[source]["solved"] += 1

        # Compute success rates by source
        source_rates = {
            source: stats["solved"] / stats["total"] if stats["total"] > 0 else 0
            for source, stats in source_stats.items()
        }

        # Proof length statistics
        verified_proofs = [r for r in results if r.verified]
        if verified_proofs:
            proof_lengths = [len(r.proof_code) for r in verified_proofs]
            avg_proof_length = np.mean(proof_lengths)
            median_proof_length = np.median(proof_lengths)
        else:
            avg_proof_length = 0
            median_proof_length = 0

        return {
            "pass_at_k": pass_at_k,
            "total_theorems": len(theorem_results),
            "total_proofs_attempted": len(results),
            "error_types": dict(error_types),
            "source_stats": dict(source_stats),
            "source_rates": source_rates,
            "avg_proof_length": avg_proof_length,
            "median_proof_length": median_proof_length,
            "avg_verification_time": np.mean([r.verification_time for r in results]),
        }

    def generate_report(self, metrics: Dict, results: List[VerificationResult]):
        """
        Generate evaluation report with text summary and visualizations.
        Only runs on rank 0.

        Args:
            metrics: Computed metrics dictionary
            results: List of verification results
        """
        # Skip on non-main ranks
        if self.rank != 0 or not metrics:
            return

        report_file = os.path.join(self.config.output_dir, "report.txt")

        # Generate text report
        with open(report_file, "w") as f:
            f.write("=" * 60 + "\n")
            f.write("Dream Lean4 Evaluation Report\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"Model: {self.config.ckpt}\n")
            f.write(f"Dataset: miniF2F validation set\n")
            f.write(f"Total theorems: {metrics['total_theorems']}\n")
            f.write(f"Proofs per theorem (k): {self.config.pass_k}\n")
            f.write(f"Total proofs generated: {metrics['total_proofs_attempted']}\n\n")

            f.write("-" * 60 + "\n")
            f.write("Pass@k Results:\n")
            f.write("-" * 60 + "\n")
            for k_name, rate in sorted(metrics["pass_at_k"].items()):
                k_val = int(k_name.split("@")[1])
                n_solved = int(rate * metrics["total_theorems"])
                f.write(
                    f"  {k_name}: {rate*100:.2f}% ({n_solved}/{metrics['total_theorems']})\n"
                )

            f.write("\n" + "-" * 60 + "\n")
            f.write("Performance by Problem Source:\n")
            f.write("-" * 60 + "\n")
            for source, stats in sorted(metrics["source_stats"].items()):
                rate = metrics["source_rates"][source]
                f.write(
                    f"  {source.upper()}: {rate*100:.2f}% ({stats['solved']}/{stats['total']})\n"
                )

            f.write("\n" + "-" * 60 + "\n")
            f.write("Error Analysis:\n")
            f.write("-" * 60 + "\n")
            total_errors = sum(metrics["error_types"].values())
            for error_type, count in sorted(
                metrics["error_types"].items(), key=lambda x: x[1], reverse=True
            ):
                pct = count / total_errors * 100 if total_errors > 0 else 0
                f.write(f"  {error_type}: {count} ({pct:.1f}%)\n")

            f.write("\n" + "-" * 60 + "\n")
            f.write("Statistics:\n")
            f.write("-" * 60 + "\n")
            f.write(
                f"  Average proof length: {metrics['avg_proof_length']:.1f} characters\n"
            )
            f.write(
                f"  Median proof length: {metrics['median_proof_length']:.0f} characters\n"
            )
            f.write(
                f"  Average verification time: {metrics['avg_verification_time']:.2f}s\n"
            )

        print(f"\nReport saved to: {report_file}")

        # Print summary to console
        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        print(f"Model: {self.config.ckpt}")
        print(f"Total theorems: {metrics['total_theorems']}")
        print(f"\nPass@k Results:")
        for k_name, rate in sorted(metrics["pass_at_k"].items()):
            n_solved = int(rate * metrics["total_theorems"])
            print(
                f"  {k_name}: {rate*100:.2f}% ({n_solved}/{metrics['total_theorems']})"
            )

        # Generate plots
        self._generate_plots(metrics, results)

    def _generate_plots(self, metrics: Dict, results: List[VerificationResult]):
        """
        Generate visualization plots.

        Args:
            metrics: Computed metrics
            results: Verification results
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns

            plots_dir = os.path.join(self.config.output_dir, "plots")
            Path(plots_dir).mkdir(exist_ok=True)

            sns.set_style("whitegrid")

            # Plot 1: Pass@k curve
            fig, ax = plt.subplots(figsize=(10, 6))
            k_values = list(range(1, self.config.pass_k + 1))
            pass_rates = [metrics["pass_at_k"][f"pass@{k}"] * 100 for k in k_values]

            ax.plot(k_values, pass_rates, marker="o", linewidth=2, markersize=8)
            ax.set_xlabel("k (number of attempts)", fontsize=12)
            ax.set_ylabel("Pass@k (%)", fontsize=12)
            ax.set_title("Pass@k Performance Curve", fontsize=14, fontweight="bold")
            ax.grid(True, alpha=0.3)
            ax.set_xticks(k_values)

            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, "pass_at_k_curve.png"), dpi=300)
            plt.close()

            # Plot 2: Error distribution
            if metrics["error_types"]:
                fig, ax = plt.subplots(figsize=(10, 6))
                error_names = list(metrics["error_types"].keys())
                error_counts = list(metrics["error_types"].values())

                colors = sns.color_palette("husl", len(error_names))
                ax.pie(
                    error_counts,
                    labels=error_names,
                    autopct="%1.1f%%",
                    startangle=90,
                    colors=colors,
                )
                ax.set_title("Error Type Distribution", fontsize=14, fontweight="bold")

                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, "error_distribution.png"), dpi=300)
                plt.close()

            # Plot 3: Performance by problem source
            if len(metrics["source_rates"]) > 1:
                fig, ax = plt.subplots(figsize=(12, 6))
                sources = list(metrics["source_rates"].keys())
                rates = [metrics["source_rates"][s] * 100 for s in sources]

                ax.bar(sources, rates, color=sns.color_palette("viridis", len(sources)))
                ax.set_xlabel("Problem Source", fontsize=12)
                ax.set_ylabel("Success Rate (%)", fontsize=12)
                ax.set_title(
                    "Performance by Problem Source", fontsize=14, fontweight="bold"
                )
                ax.set_ylim(0, 100)

                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, "source_breakdown.png"), dpi=300)
                plt.close()

            print(f"Plots saved to: {plots_dir}/")

        except ImportError:
            print("Warning: matplotlib/seaborn not available, skipping plots")


def main():
    """Main entry point."""
    # Load config from CLI and defaults
    cli_config = OmegaConf.from_cli()

    # Create default config
    default_config = OmegaConf.structured(EvalConfig)

    # Merge configs (CLI overrides defaults)
    config = OmegaConf.merge(default_config, cli_config)

    # Convert to EvalConfig object
    eval_config = EvalConfig(**config)

    print("=" * 60)
    print("Lean4 Evaluation Configuration")
    print("=" * 60)
    print(OmegaConf.to_yaml(config))
    print("=" * 60)

    # Initialize evaluator
    evaluator = LeanEvaluator(eval_config)

    # Run evaluation pipeline
    if eval_config.mode in ["generate", "both"]:
        proofs_file = evaluator.generate_proofs_batch()
    else:
        proofs_file = None

    if eval_config.mode in ["verify", "both"]:
        results = evaluator.verify_proofs_parallel(proofs_file)
        metrics = evaluator.compute_metrics(results)
        evaluator.generate_report(metrics, results)


if __name__ == "__main__":
    main()
