# Enhanced Dream Gradio App with Lean4 Theorem Proving Support
import os

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch
import time
import gradio as gr
from transformers import AutoModel, AutoTokenizer
import copy
import traceback
import threading
import json
import re
from typing import Optional, Dict, List, Tuple
import sys

# Add eval directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "eval"))
from lean4_verifier import LeanREPL

# --- Model Loading ---
model_path = "Dream-org/Dream-v0-Instruct-7B"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

try:
    print("Loading model with bfloat16...")
    dtype = torch.bfloat16
    model = AutoModel.from_pretrained(
        model_path, torch_dtype=dtype, trust_remote_code=True
    )
    print(f"Model loaded successfully with {dtype}.")
except Exception as e:
    print(f"Fatal Error loading model: {e}")
    print(traceback.format_exc())
    exit()

# --- Tokenizer Loading ---
try:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    print("Tokenizer loaded successfully.")
except Exception as e:
    print(f"Fatal Error loading tokenizer: {e}")
    print(traceback.format_exc())
    exit()

mask_token_id = tokenizer.mask_token_id if tokenizer.mask_token_id is not None else -100
mask_token_str = "[MASK]"

# --- Move model to device ---
try:
    model = model.to(device).eval()
    print(f"Model moved to {device} and set to eval mode.")
except Exception as e:
    print(f"Fatal Error moving model to device: {e}")
    print(traceback.format_exc())
    exit()

# --- Load miniF2F Dataset ---
MINIF2F_PATH = "eval/data/minif2f_lean4.jsonl"
LEAN_PROJECT_PATH = "/home/riyaz/miniF2F-lean4"


def load_minif2f_dataset():
    """Load miniF2F dataset from jsonl file."""
    problems = []
    try:
        with open(MINIF2F_PATH, "r") as f:
            for line in f:
                if line.strip():
                    problems.append(json.loads(line))
        print(f"Loaded {len(problems)} problems from miniF2F dataset")
        return problems
    except Exception as e:
        print(f"Error loading miniF2F dataset: {e}")
        return []


# Load dataset globally
MINIF2F_PROBLEMS = load_minif2f_dataset()


def get_problems_by_source():
    """Group problems by their source/category."""
    problems_by_source = {}
    for prob in MINIF2F_PROBLEMS:
        # Extract source from problem name
        name = prob.get("name", prob.get("id", ""))
        source = name.split("_")[0].upper() if "_" in name else "OTHER"

        if source not in problems_by_source:
            problems_by_source[source] = []
        problems_by_source[source].append(prob)

    return problems_by_source


def get_problem_by_id(problem_id: str) -> Optional[Dict]:
    """Get a specific problem by its ID."""
    for prob in MINIF2F_PROBLEMS:
        if prob.get("id") == problem_id or prob.get("name") == problem_id:
            return prob
    return None


def format_problem_choices():
    """Format problems for dropdown display."""
    choices = []
    for prob in MINIF2F_PROBLEMS:
        prob_id = prob.get("id", prob.get("name", "unknown"))
        informal = prob.get("informal_stmt", "")[:100]  # First 100 chars
        informal = informal.replace("\n", " ")
        choices.append(f"{prob_id}: {informal}...")
    return choices


# --- Lean Code Extraction ---
def extract_lean_code(text: str) -> List[str]:
    """Extract Lean code from generated text."""
    # Pattern 1: Code blocks with ```lean or ```
    code_block_pattern = r"```(?:lean)?\s*\n?(.*?)```"
    code_blocks = re.findall(code_block_pattern, text, re.DOTALL)

    if code_blocks:
        return [block.strip() for block in code_blocks if block.strip()]

    # Pattern 2: Look for theorem/proof keywords
    if "theorem" in text.lower() or ":=" in text or "by" in text.lower():
        # Might be raw Lean code
        return [text.strip()]

    return []


# --- Lean Proof Verification ---
class LeanVerifier:
    """Wrapper for Lean REPL verification in Gradio."""

    def __init__(self):
        self.repl = None
        self.project_path = LEAN_PROJECT_PATH

    def initialize(self):
        """Initialize REPL connection."""
        if self.repl is None:
            try:
                self.repl = LeanREPL(self.project_path, timeout=30.0)
                return True, "REPL initialized successfully"
            except Exception as e:
                return False, f"Failed to initialize REPL: {e}"
        return True, "REPL already initialized"

    def verify_proof(self, problem: Dict, proof_code: str) -> Tuple[bool, str, float]:
        """
        Verify a Lean proof for a given problem.

        Returns:
            (verified, error_message, verification_time)
        """
        start_time = time.time()

        print(f"\n[DEBUG] verify_proof called")
        print(f"[DEBUG] Problem ID: {problem.get('id', 'UNKNOWN')}")
        print(f"[DEBUG] Proof code length: {len(proof_code)} chars")
        print(f"[DEBUG] Proof code preview: {proof_code[:100]}...")

        # Initialize REPL if needed
        success, msg = self.initialize()
        if not success:
            print(f"[DEBUG] REPL initialization failed: {msg}")
            return False, msg, time.time() - start_time

        print(f"[DEBUG] REPL initialized successfully")

        try:
            # Load headers
            header = problem.get("header", "")
            print(f"[DEBUG] Loading headers... (length: {len(header)} chars)")
            success, error = self.repl.load_headers(header)
            if not success:
                print(f"[DEBUG] Header load failed: {error}")
                return False, f"Header load error: {error}", time.time() - start_time

            print(f"[DEBUG] Headers loaded successfully")

            # Verify proof
            formal_stmt = problem.get("formal_statement", "")
            print(f"[DEBUG] Verifying proof... formal_stmt length: {len(formal_stmt)}")
            verified, error_msg, has_sorries = self.repl.verify_proof(
                formal_stmt, proof_code
            )

            print(
                f"[DEBUG] Verification complete: verified={verified}, has_sorries={has_sorries}"
            )
            print(f"[DEBUG] formal_stmt preview: {formal_stmt[:100]}...")
            print(f"[DEBUG] proof_code preview: {proof_code[:100]}...")

            verification_time = time.time() - start_time

            if has_sorries:
                return False, "Proof contains 'sorry' (incomplete)", verification_time
            elif verified:
                return True, "", verification_time
            else:
                return False, error_msg, verification_time

        except Exception as e:
            print(f"[DEBUG] Exception during verification: {str(e)}")
            traceback.print_exc()
            return False, f"Verification exception: {str(e)}", time.time() - start_time

    def close(self):
        """Close REPL connection."""
        if self.repl:
            self.repl.close()
            self.repl = None


# Global verifier instance
lean_verifier = LeanVerifier()


# --- Helper Functions ---
def format_gradio_history_to_messages(history):
    messages = []
    if not history:
        return messages
    for pair in history:
        user_msg, assistant_msg = pair
        messages.append({"role": "user", "content": user_msg})
        if assistant_msg is not None:
            messages.append({"role": "assistant", "content": str(assistant_msg)})
    return messages


def add_user_message_to_gradio_history(history, message):
    if not history:
        history = []
    return history + [[message, None]]


# --- Modified Main Generation Function with Real-Time Visualization ---
def dream_generate_with_visualization(
    history, max_new_tokens, steps, temperature, top_p, top_k, delay, alg, alg_temp
):
    print("\n--- Starting dream_generate_with_visualization ---")
    print(
        f"Parameters: max_new_tokens={max_new_tokens}, steps={steps}, temperature={temperature}, top_p={top_p}, top_k={top_k}, delay={delay}, alg={alg}, alg_temp={alg_temp}"
    )

    messages_for_model = format_gradio_history_to_messages(history)

    try:
        inputs = tokenizer.apply_chat_template(
            messages_for_model,
            return_tensors="pt",
            return_dict=True,
            add_generation_prompt=True,
        )
        input_ids = inputs.input_ids.to(device)
        attention_mask = inputs.attention_mask.to(device)
        prompt_length = input_ids.shape[1]
        print(f"Prompt length: {prompt_length}, input_ids device: {input_ids.device}")
    except Exception as e:
        print(f"Error during input tokenization/processing: {e}")
        error_message = f"Input processing error: {e}"
        current_history = copy.deepcopy(history)
        if current_history:
            current_history[-1][1] = f"Error: {error_message}"
        else:
            current_history = [["System", f"Error: {error_message}"]]
        yield format_gradio_history_to_messages(
            current_history
        ), error_message, current_history
        return

    # save histories
    visualization_token_states = []

    # Hook function for saving histories
    def my_generation_tokens_hook(step, x, logits):
        visualization_token_states.append(x[0].clone().cpu())
        return x

    effective_top_k = top_k if top_k > 0 else None

    # save final output or error
    output_container = {}

    def generation_func():
        try:
            output = model.diffusion_generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                output_history=False,
                return_dict_in_generate=True,
                steps=steps,
                temperature=temperature,
                top_p=top_p,
                top_k=effective_top_k,
                alg=alg,
                alg_temp=alg_temp,
                generation_tokens_hook_func=my_generation_tokens_hook,
            )
            output_container["output"] = output
        except Exception as e:
            output_container["error"] = e

    gen_thread = threading.Thread(target=generation_func)
    gen_thread.start()

    intermediate_history = copy.deepcopy(history)

    while len(visualization_token_states) == 0:
        time.sleep(0.01)  # wait for the first generation
    first_state = visualization_token_states[0]
    gen_length = first_state.shape[0] - prompt_length
    previous_tokens = [mask_token_id] * gen_length
    last_yielded = 0

    # check if new generations are added
    while gen_thread.is_alive() or last_yielded < len(visualization_token_states):
        current_length = len(visualization_token_states)
        while last_yielded < current_length:
            state_tensor = visualization_token_states[last_yielded]
            current_state_tensor = state_tensor[prompt_length:]
            current_tokens = current_state_tensor.tolist()
            colored_tokens = []
            # construct colorful token list
            for idx, token_id in enumerate(current_tokens):
                if token_id == mask_token_id:
                    colored_tokens.append((mask_token_str, "#444444"))
                else:
                    if previous_tokens[idx] == mask_token_id:
                        token_str = tokenizer.decode(
                            [token_id], skip_special_tokens=True
                        )
                        colored_tokens.append((token_str, "#66CC66"))
                    else:
                        token_str = tokenizer.decode(
                            [token_id], skip_special_tokens=True
                        )
                        colored_tokens.append((token_str, "#6699CC"))
            previous_tokens = current_tokens
            # update current states
            intermediate_history[-1][1] = f"⏳ Step {last_yielded}/{current_length - 1}"
            messages_for_chatbot_update = format_gradio_history_to_messages(
                intermediate_history
            )
            yield messages_for_chatbot_update, colored_tokens, history
            last_yielded += 1
        time.sleep(delay)

    # to ensure thread ends
    gen_thread.join()

    # check if there is any error
    if "error" in output_container:
        error_message = f"Error during model generation: {output_container['error']}"
        current_history = copy.deepcopy(history)
        if current_history:
            current_history[-1][1] = f"Error: {error_message}"
        else:
            current_history = [["System", f"Error: {error_message}"]]
        yield format_gradio_history_to_messages(
            current_history
        ), error_message, current_history
        return

    # --- final result processing ---
    print("Processing final result...")
    try:
        output = output_container["output"]
        final_tokens_tensor = output.sequences[0][prompt_length:]
        final_tokens_list = final_tokens_tensor.tolist()
        colored_final = []
        for token_id in final_tokens_list:
            if token_id == mask_token_id:
                colored_final.append((mask_token_str, "#444444"))
            else:
                token_str = tokenizer.decode([token_id], skip_special_tokens=True)
                colored_final.append((token_str, "#6699CC"))
        final_text = tokenizer.decode(
            final_tokens_list,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()
        history[-1][1] = final_text
        final_messages_for_chatbot = format_gradio_history_to_messages(history)
        print("Yielding final result.")
        yield final_messages_for_chatbot, colored_final, history
    except Exception as e:
        print(f"Error processing final output: {e}")
        error_message = f"Error processing final output: {e}"
        current_history = copy.deepcopy(history)
        if current_history:
            current_history[-1][1] = f"Error processing output: {error_message}"
        else:
            current_history = [["System", f"Error processing output: {error_message}"]]
        yield format_gradio_history_to_messages(
            current_history
        ), error_message, current_history

    print("--- Exiting dream_generate_with_visualization normally ---")


# --- Bot Response Generator Wrapper with Verification ---
def bot_response_generator(
    history,
    max_new_tokens,
    steps,
    temperature,
    top_p,
    top_k,
    delay,
    alg,
    alg_temp,
    enable_verification,
    current_problem_id,
):
    if not history or history[-1][1] is not None:
        print(
            "Skipping bot response: No history or last message already has a response."
        )
        yield format_gradio_history_to_messages(history), "", history, ""
        return

    # Generate response
    for messages, vis_tokens, updated_history in dream_generate_with_visualization(
        history, max_new_tokens, steps, temperature, top_p, top_k, delay, alg, alg_temp
    ):
        yield messages, vis_tokens, updated_history, ""

    # If verification is enabled and we have a final response
    if enable_verification and updated_history and updated_history[-1][1]:
        response_text = updated_history[-1][1]

        # Extract Lean code
        lean_codes = extract_lean_code(response_text)

        if lean_codes:
            # Get the problem
            problem = (
                get_problem_by_id(current_problem_id) if current_problem_id else None
            )

            if problem:
                verification_html = "<div style='margin-top: 10px; padding: 10px; border-radius: 5px; background-color: #f0f0f0;'>"
                verification_html += "<b>🔍 Lean4 Verification Results:</b><br/>"

                for i, code in enumerate(lean_codes):
                    verification_html += f"<br/><b>Code Block {i+1}:</b><br/>"
                    verified, error_msg, ver_time = lean_verifier.verify_proof(
                        problem, code
                    )

                    if verified:
                        verification_html += f"<span style='color: green; font-weight: bold;'>✅ VERIFIED</span> ({ver_time:.2f}s)"
                    else:
                        verification_html += f"<span style='color: red; font-weight: bold;'>❌ FAILED</span> ({ver_time:.2f}s)<br/>"
                        verification_html += f"<span style='color: #666; font-size: 0.9em;'>Error: {error_msg}</span>"

                verification_html += "</div>"
                yield messages, vis_tokens, updated_history, verification_html
            else:
                yield messages, vis_tokens, updated_history, "<div style='color: orange;'>⚠️ No problem loaded for verification</div>"
        else:
            yield messages, vis_tokens, updated_history, "<div style='color: gray;'>No Lean code detected in response</div>"
    else:
        yield messages, vis_tokens, updated_history, ""


# --- User Message Submission Handler ---
def user_message_submitted(message, history):
    if not message or not message.strip():
        return history, format_gradio_history_to_messages(history), ""
    new_history = add_user_message_to_gradio_history(history, message)
    messages_for_chatbot = format_gradio_history_to_messages(new_history)
    return new_history, messages_for_chatbot, ""


# --- Problem Loading Functions ---
def load_selected_problem(problem_choice):
    """Load selected problem and return details for display."""
    if not problem_choice:
        return "No problem selected", "", "", ""

    # Extract problem ID from choice string
    problem_id = problem_choice.split(":")[0].strip()
    problem = get_problem_by_id(problem_id)

    if not problem:
        return "Problem not found", "", "", problem_id

    informal_stmt = problem.get("informal_stmt", "N/A")
    formal_stmt = problem.get("formal_statement", "N/A")

    # Format informal statement nicely
    informal_display = (
        f"**Problem ID:** {problem_id}\n\n**Problem Statement:**\n{informal_stmt}"
    )

    return informal_display, formal_stmt, problem_id, problem_id


def load_problem_as_prompt(problem_choice):
    """Load problem into textbox as a staged prompt."""
    if not problem_choice:
        return "", "", False

    problem_id = problem_choice.split(":")[0].strip()
    problem = get_problem_by_id(problem_id)

    if not problem:
        return "Problem not found", "", False

    informal_stmt = problem.get("informal_stmt", "")
    formal_stmt = problem.get("formal_statement", "")

    # Create prompt
    prompt = f"Prove the following theorem in Lean4:\n\n{informal_stmt}\n\nFormal statement:\n{formal_stmt}\n\nProvide a complete proof."

    # Return: prompt text for textbox, problem_id, enable_verification=True
    return prompt, problem_id, True


def load_formal_only(problem_choice):
    """Load formal statement only into textbox."""
    if not problem_choice:
        return "", "", False

    problem_id = problem_choice.split(":")[0].strip()
    problem = get_problem_by_id(problem_id)

    if not problem:
        return "Problem not found", "", False

    formal_stmt = problem.get("formal_statement", "")

    # Return: formal statement for textbox, problem_id, enable_verification=True
    return formal_stmt, problem_id, True


# --- Custom CSS ---
css = """
/* Make chatbot text selectable */
.gradio-container .prose ::selection { background-color: #ACE6FF; }
.gradio-container .prose ::-moz-selection { background-color: #ACE6FF; }

/* Better spacing */
.gradio-container {
    font-family: 'Inter', sans-serif;
}

/* Tab styling */
.tab-nav {
    font-weight: 600;
}

/* Status badge styling */
.status-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 12px;
    font-weight: bold;
    font-size: 0.9em;
}

.status-verified {
    background-color: #d4edda;
    color: #155724;
}

.status-failed {
    background-color: #f8d7da;
    color: #721c24;
}

.status-incomplete {
    background-color: #fff3cd;
    color: #856404;
}

/* Problem display */
.problem-display {
    background-color: #f8f9fa;
    padding: 15px;
    border-radius: 8px;
    border-left: 4px solid #007bff;
}

/* Formal statement display */
.formal-statement {
    font-family: 'Monaco', 'Courier New', monospace;
    background-color: #2d2d2d;
    color: #f8f8f2;
    padding: 12px;
    border-radius: 6px;
    font-size: 0.9em;
    overflow-x: auto;
}
"""

# --- Gradio UI ---
with gr.Blocks(css=css, theme=gr.themes.Default()) as demo:
    gr.Markdown(
        """
    # 🌟 Dream Diffusion Model with Lean4 Theorem Proving

    Interact with the **Dream-v0-Instruct-7B** model and verify mathematical proofs with Lean4.

    **Model:** [Dream-org/Dream-v0-Instruct-7B](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B) | **Dataset:** miniF2F (244 validation problems)
    """
    )

    chat_history_state = gr.State([])
    current_problem_state = gr.State("")

    with gr.Tabs() as tabs:
        # ==================== TAB 1: CHAT INTERFACE ====================
        with gr.Tab("💬 Chat & Prove"):
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot_display = gr.Chatbot(
                        label="Conversation", height=500, type="messages"
                    )

                    with gr.Group():
                        with gr.Row():
                            user_input_textbox = gr.Textbox(
                                label="Your Message",
                                placeholder="Type your message or load a problem from the Lean4 Problems tab...",
                                scale=4,
                                show_label=False,
                                container=False,
                            )
                            send_button = gr.Button("Send", scale=1, variant="primary")

                    # Lean Verification Toggle
                    with gr.Row():
                        enable_lean_verification = gr.Checkbox(
                            label="🔍 Enable Lean4 Verification",
                            value=False,
                            info="Automatically verify Lean proofs in responses",
                        )
                        problem_id_display = gr.Textbox(
                            label="Current Problem",
                            value="",
                            interactive=False,
                            scale=2,
                        )

                    # Verification Results Panel
                    verification_results = gr.HTML(
                        label="Verification Results", value=""
                    )

                with gr.Column(scale=2):
                    with gr.Accordion("🎨 Diffusion Process Visualization", open=False):
                        vis_output_display = gr.HighlightedText(
                            label="Token Generation",
                            show_legend=True,
                            combine_adjacent=False,
                        )

            with gr.Accordion("⚙️ Generation Parameters", open=False):
                with gr.Row():
                    max_new_tokens_slider = gr.Slider(
                        16, 512, value=128, step=16, label="Max New Tokens"
                    )
                    steps_slider = gr.Slider(
                        8, 512, value=128, step=8, label="Diffusion Steps"
                    )

                with gr.Row():
                    temperature_slider = gr.Slider(
                        0.0,
                        1.0,
                        value=0.0,
                        step=0.05,
                        label="Temperature (0 = deterministic)",
                    )
                    top_p_slider = gr.Slider(
                        0.0, 1.0, value=0.95, step=0.05, label="Top-p (0 = disabled)"
                    )

                with gr.Row():
                    top_k_slider = gr.Slider(
                        0, 100, value=0, step=1, label="Top-k (0 = disabled)"
                    )
                    delay_slider = gr.Slider(
                        0.0,
                        0.5,
                        value=0.02,
                        step=0.01,
                        label="Visualization Delay (seconds)",
                    )

                with gr.Row():
                    alg_dropdown = gr.Dropdown(
                        choices=["origin", "maskgit_plus", "topk_margin", "entropy"],
                        value="entropy",
                        label="Algorithm (alg)",
                    )
                    alg_temp_slider = gr.Slider(
                        0.0,
                        1.0,
                        value=0.1,
                        step=0.01,
                        label="Algorithm Temperature (alg_temp)",
                    )

            clear_button = gr.Button("🗑️ Clear Chat", variant="secondary")

        # ==================== TAB 2: LEAN4 PROBLEMS ====================
        with gr.Tab("📚 Lean4 Problems"):
            gr.Markdown("### Browse and load problems from the miniF2F validation set")

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("#### 🔍 Problem Browser")

                    problem_dropdown = gr.Dropdown(
                        choices=format_problem_choices(),
                        label="Select Problem",
                        info=f"{len(MINIF2F_PROBLEMS)} problems available",
                        filterable=True,
                    )

                    with gr.Row():
                        load_full_button = gr.Button(
                            "📝 Load as Prompt", variant="primary"
                        )
                        load_formal_button = gr.Button(
                            "📋 Load Formal Only", variant="secondary"
                        )

                with gr.Column(scale=2):
                    gr.Markdown("#### 📖 Problem Details")

                    informal_display = gr.Markdown("Select a problem to view details")

                    gr.Markdown("**Formal Statement (Lean4):**")
                    formal_display = gr.Code(
                        value="",
                        language="python",  # Use python for syntax highlighting (closest to Lean)
                        label="",
                        interactive=False,
                    )

                    hidden_problem_id = gr.Textbox(visible=False)

    # ==================== EVENT HANDLERS ====================

    def clear_conversation():
        return [], [], "", "", ""

    clear_button.click(
        fn=clear_conversation,
        inputs=[],
        outputs=[
            chat_history_state,
            chatbot_display,
            user_input_textbox,
            vis_output_display,
            verification_results,
        ],
        queue=False,
    )

    generation_params = [
        max_new_tokens_slider,
        steps_slider,
        temperature_slider,
        top_p_slider,
        top_k_slider,
        delay_slider,
        alg_dropdown,
        alg_temp_slider,
    ]

    submit_event_args = dict(
        fn=user_message_submitted,
        inputs=[user_input_textbox, chat_history_state],
        outputs=[chat_history_state, chatbot_display, user_input_textbox],
    )

    bot_response_event_args = dict(
        fn=bot_response_generator,
        inputs=[chat_history_state]
        + generation_params
        + [enable_lean_verification, current_problem_state],
        outputs=[
            chatbot_display,
            vis_output_display,
            chat_history_state,
            verification_results,
        ],
    )

    submit_action = user_input_textbox.submit(**submit_event_args)
    submit_action.then(
        lambda: ("", ""),
        inputs=None,
        outputs=[vis_output_display, verification_results],
    )
    submit_action.then(**bot_response_event_args)

    send_action = send_button.click(**submit_event_args)
    send_action.then(
        lambda: ("", ""),
        inputs=None,
        outputs=[vis_output_display, verification_results],
    )
    send_action.then(**bot_response_event_args)

    # Problem browser events
    problem_dropdown.change(
        fn=load_selected_problem,
        inputs=[problem_dropdown],
        outputs=[
            informal_display,
            formal_display,
            hidden_problem_id,
            problem_id_display,
        ],
    )

    load_full_button.click(
        fn=load_problem_as_prompt,
        inputs=[problem_dropdown],
        outputs=[user_input_textbox, current_problem_state, enable_lean_verification],
    )

    load_formal_button.click(
        fn=load_formal_only,
        inputs=[problem_dropdown],
        outputs=[user_input_textbox, current_problem_state, enable_lean_verification],
    )

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🚀 Starting Enhanced Dream App with Lean4 Support")
    print("=" * 60)
    print(f"📊 Loaded {len(MINIF2F_PROBLEMS)} problems from miniF2F")
    print(f"🔧 Lean project path: {LEAN_PROJECT_PATH}")
    print("=" * 60 + "\n")

    demo.queue(max_size=10, default_concurrency_limit=1).launch(share=True, debug=True)
