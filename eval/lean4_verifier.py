"""
Lean REPL wrapper for parallel proof verification.
Supports batch verification across multiple CPU workers.
"""

import json
import subprocess
import multiprocessing as mp
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import time
import select
from tqdm import tqdm


@dataclass
class VerificationResult:
    """Result of a single proof verification."""

    theorem_id: str
    proof_idx: int
    proof_code: str
    verified: bool
    error_msg: Optional[str]
    has_sorries: bool
    verification_time: float


class LeanREPL:
    """Wrapper for Lean REPL subprocess communication."""

    def __init__(
        self,
        project_path: str,
        timeout: float = 30.0,
        repl_bin: str = "/home/riyaz/repl/.lake/build/bin/repl",
    ):
        """
        Initialize Lean REPL subprocess.

        Args:
            project_path: Path to the Lean project (e.g., /path/to/miniF2F-lean4) for lake env context
            timeout: Timeout in seconds for each verification
            repl_bin: Path to the REPL binary
        """
        self.project_path = project_path
        self.repl_bin = repl_bin
        self.timeout = timeout
        self.process = None
        self.env_counter = 0
        self._start_repl()

    def _start_repl(self):
        """Start the REPL subprocess using lake env for proper project context."""
        try:
            self.process = subprocess.Popen(
                ["lake", "env", self.repl_bin],
                cwd=self.project_path,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to start REPL at {self.project_path}: {e}")

    def _send_command(self, cmd_dict: Dict) -> Dict:
        """
        Send a JSON command to REPL and get response.

        Args:
            cmd_dict: Dictionary to send as JSON

        Returns:
            Response dictionary
        """
        try:
            # Send command
            cmd_json = json.dumps(cmd_dict) + "\n\n"
            self.process.stdin.write(cmd_json)
            self.process.stdin.flush()

            # Accumulate response text and try to parse as JSON
            accumulated_text = ""
            start_time = time.time()

            while time.time() - start_time < self.timeout:
                # Check if data is available with 0.1s timeout
                ready, _, _ = select.select([self.process.stdout], [], [], 0.1)

                if not ready:
                    # No data available, try parsing what we have
                    if accumulated_text.strip():
                        try:
                            return json.loads(accumulated_text)
                        except json.JSONDecodeError:
                            # Not complete yet, keep waiting
                            continue
                    continue

                # Read a line
                line = self.process.stdout.readline()
                if not line:
                    break

                accumulated_text += line

                # Try to parse as JSON after each line
                try:
                    result = json.loads(accumulated_text)
                    print(f"[DEBUG] REPL response: {accumulated_text[:200]}...")  # Debug print
                    return result
                except json.JSONDecodeError:
                    # Not complete yet, keep reading
                    continue

            # Timeout reached
            return {"error": f"REPL timeout after {self.timeout}s"}

        except Exception as e:
            return {"error": f"Communication error: {e}"}

    def load_headers(self, header: str) -> Tuple[bool, str]:
        """
        Load header imports into REPL environment.

        Args:
            header: Import statements (e.g., "import Mathlib.Data.Real.Basic")

        Returns:
            (success, error_message)
        """
        # For miniF2F, use the consolidated import instead of individual imports
        # This ensures all namespaces are properly available
        minif2f_header = "import MiniF2F.Minif2fImport\n\n" + "\n".join(
            line for line in header.split("\n") if line.strip().startswith("open ")
        )

        response = self._send_command({"cmd": minif2f_header})

        if "env" in response:
            self.env_counter = response["env"]

            # Check for errors
            if "messages" in response:
                error_msgs = [
                    msg
                    for msg in response["messages"]
                    if msg.get("severity") == "error"
                ]
                if error_msgs:
                    return False, error_msgs[0].get("data", "Unknown header error")

            return True, ""
        else:
            return False, response.get("error", "Failed to load headers")

    def verify_proof(
        self, theorem_statement: str, proof_code: str
    ) -> Tuple[bool, str, bool]:
        """
        Verify a Lean proof.

        Args:
            theorem_statement: The theorem statement (e.g., "theorem foo : 1 + 1 = 2")
            proof_code: The proof (e.g., "by norm_num" or "rfl")

        Returns:
            (is_verified, error_message, has_sorries)
        """
        # Remove "sorry" from statement if present and add proof
        theorem_clean = theorem_statement.replace(":= sorry", "").strip()
        full_code = f"{theorem_clean} := {proof_code}"

        # Send to REPL
        response = self._send_command({"cmd": full_code, "env": self.env_counter})

        # Update environment counter for next command
        if "env" in response:
            self.env_counter = response["env"]

        # Check for sorries (incomplete proofs)
        has_sorries = len(response.get("sorries", [])) > 0

        # Check for error messages
        if "messages" in response:
            error_msgs = [
                msg for msg in response["messages"] if msg.get("severity") == "error"
            ]
            if error_msgs:
                error_text = error_msgs[0].get("data", "Unknown error")
                return False, error_text, has_sorries

        # Check for other errors
        if "error" in response:
            return False, response["error"], has_sorries

        # Success if no sorries and no errors
        if not has_sorries:
            return True, "", False
        else:
            return False, "Proof contains sorry (incomplete)", True

    def close(self):
        """Clean up REPL subprocess."""
        if self.process:
            try:
                self.process.stdin.close()
            except (BrokenPipeError, OSError):
                pass  # Process may have already terminated
            self.process.terminate()
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.process.kill()  # Force kill if doesn't terminate
                self.process.wait()


def verify_worker(
    worker_id: int, proofs_chunk: List[Dict], project_path: str, timeout: float = 30.0
) -> List[VerificationResult]:
    """
    Worker function for parallel proof verification.

    Args:
        worker_id: Unique worker identifier
        proofs_chunk: List of proof dictionaries to verify
        project_path: Path to Lean project directory (e.g., /path/to/miniF2F-lean4)
        timeout: Verification timeout per proof

    Returns:
        List of VerificationResult objects
    """
    results = []
    repl = None

    try:
        # Initialize REPL for this worker
        repl = LeanREPL(project_path, timeout=timeout)

        # Process each proof in the chunk
        for i, proof_data in enumerate(proofs_chunk):
            theorem_id = proof_data["id"]
            header = proof_data["header"]
            theorem_statement = proof_data["formal_statement"]
            proof_idx = proof_data["proof_idx"]
            proof_code = proof_data["proof"]

            start_time = time.time()

            try:
                # Load headers (they should be the same for all in miniF2F, but reload to be safe)
                print(
                    f"Worker {worker_id}: [IN PROGRESS] starting processing of proof {i+1}/{len(proofs_chunk)}"
                )
                success, error = repl.load_headers(header)
                if not success:
                    results.append(
                        VerificationResult(
                            theorem_id=theorem_id,
                            proof_idx=proof_idx,
                            proof_code=proof_code,
                            verified=False,
                            error_msg=f"Header load error: {error}",
                            has_sorries=False,
                            verification_time=time.time() - start_time,
                        )
                    )
                    print(
                        f"Worker {worker_id}: [DONE] Processed {i + 1}/{len(proofs_chunk)} proofs"
                    )
                    continue

                # Verify the proof
                verified, error_msg, has_sorries = repl.verify_proof(
                    theorem_statement, proof_code
                )

                results.append(
                    VerificationResult(
                        theorem_id=theorem_id,
                        proof_idx=proof_idx,
                        proof_code=proof_code,
                        verified=verified,
                        error_msg=error_msg if not verified else None,
                        has_sorries=has_sorries,
                        verification_time=time.time() - start_time,
                    )
                )

                # Simple progress logging without tqdm
                if True or (i + 1) % 10 == 0 or i == len(proofs_chunk) - 1:
                    print(
                        f"Worker {worker_id}: [DONE] Processed {i + 1}/{len(proofs_chunk)} proofs"
                    )

            except Exception as e:
                print(
                    f"Worker {worker_id}: [ERROR] Exception processing proof {i+1}/{len(proofs_chunk)}: {str(e)}"
                )
                results.append(
                    VerificationResult(
                        theorem_id=theorem_id,
                        proof_idx=proof_idx,
                        proof_code=proof_code,
                        verified=False,
                        error_msg=f"Verification exception: {str(e)}",
                        has_sorries=False,
                        verification_time=time.time() - start_time,
                    )
                )
                print(
                    f"Worker {worker_id}: [DONE] Processed {i + 1}/{len(proofs_chunk)} proofs"
                )

    finally:
        if repl:
            repl.close()

    return results


def verify_proofs_parallel(
    proofs: List[Dict], project_path: str, n_workers: int = 32, timeout: float = 30.0
) -> List[VerificationResult]:
    """
    Verify multiple proofs in parallel using multiprocessing.

    Args:
        proofs: List of proof dictionaries, each containing:
                {id, header, formal_statement, proof_idx, proof}
        project_path: Path to Lean project directory (e.g., /path/to/miniF2F-lean4)
        n_workers: Number of parallel workers
        timeout: Verification timeout per proof

    Returns:
        List of VerificationResult objects
    """
    # Split proofs into chunks for workers
    chunk_size = (len(proofs) + n_workers - 1) // n_workers
    proof_chunks = [
        proofs[i : i + chunk_size] for i in range(0, len(proofs), chunk_size)
    ]

    # Filter out empty chunks
    proof_chunks = [chunk for chunk in proof_chunks if chunk]

    actual_workers = len(proof_chunks)

    print(f"Starting verification with {actual_workers} workers...")
    print(f"Total proofs: {len(proofs)}")

    # Run verification in parallel with timeout handling
    with mp.Pool(processes=actual_workers) as pool:
        worker_args = [
            (worker_id, chunk, project_path, timeout)
            for worker_id, chunk in enumerate(proof_chunks)
        ]

        # Use starmap_async with timeout to prevent indefinite hanging
        # Set a generous timeout: timeout_per_proof * proofs_per_worker * 2 (for safety margin)
        max_proofs_per_worker = max(len(chunk) for chunk in proof_chunks)
        pool_timeout = timeout * max_proofs_per_worker * 2

        print(
            f"Pool timeout: {pool_timeout:.1f}s ({timeout}s per proof * {max_proofs_per_worker} max proofs * 2 safety margin)"
        )

        try:
            async_result = pool.starmap_async(verify_worker, worker_args)
            results_nested = async_result.get(timeout=pool_timeout)
        except mp.TimeoutError:
            print(f"\n⚠️  WARNING: Pool timed out after {pool_timeout:.1f}s!")
            print("Some workers may have hung. Terminating pool...")
            pool.terminate()
            pool.join()
            raise RuntimeError(
                f"Verification timed out after {pool_timeout:.1f}s. "
                "Some REPL processes may have hung. Try reducing n_workers or increasing timeout."
            )

    print("\nVerification completed!")

    # Flatten results
    results = [result for worker_results in results_nested for result in worker_results]

    return results
