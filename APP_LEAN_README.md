# 🌟 Enhanced Dream Gradio App with Lean4 Theorem Proving

An interactive web interface for the Dream diffusion language model with integrated Lean4 theorem proving capabilities.

## Features

### 🎯 Dual-Mode Interface

#### Tab 1: 💬 Chat & Prove
- **Interactive Chat**: Standard chat interface with the Dream-v0-Instruct-7B model
- **Real-time Diffusion Visualization**: Watch tokens being generated step-by-step
- **Lean4 Verification**: Toggle automatic proof verification
- **Verification Results Panel**: Instant feedback on proof correctness with:
  - ✅ **VERIFIED**: Proof is correct and complete
  - ❌ **FAILED**: Proof has errors (with error message)
  - ⚠️ **INCOMPLETE**: Proof contains `sorry` placeholders
  - Verification time displayed

#### Tab 2: 📚 Lean4 Problems
- **Problem Browser**: Browse 244 miniF2F validation problems
- **Filterable Dropdown**: Search by problem ID or keywords
- **Problem Details**: View informal (natural language) and formal (Lean4) statements
- **Load Options**:
  - **Load as Prompt**: Inserts full problem with instruction into chat
  - **Load Formal Only**: Inserts just the theorem signature

### 🔍 Lean4 Verification System

The app automatically:
1. Extracts Lean code from model responses (```lean blocks or raw code)
2. Verifies proofs using the Lean REPL from miniF2F-lean4 project
3. Displays verification results with error details
4. Supports multiple code blocks in a single response

### 🎨 Enhanced UI

- **Modern Design**: Clean, professional interface with custom CSS
- **Expandable Sections**: Collapsible parameter controls and visualization
- **Color-Coded Status**: Visual feedback for verification results
- **Better Typography**: Improved readability and spacing
- **Syntax Highlighting**: Code blocks with proper Lean4 syntax highlighting

## Usage

### Running the App

```bash
cd /home/riyaz/Dream
python app_lean.py
```

The app will:
1. Load the Dream model (~30 seconds)
2. Load miniF2F dataset (244 problems)
3. Launch Gradio interface with share link

### Workflow Examples

#### Example 1: Browse and Solve a Problem

1. Go to **"📚 Lean4 Problems"** tab
2. Select a problem (e.g., "amc12a_2019_21")
3. View the problem statement and formal theorem
4. Click **"📝 Load as Prompt"**
5. Switch to **"💬 Chat & Prove"** tab
6. Enable **"🔍 Enable Lean4 Verification"**
7. Click **Send** to generate proof
8. View automatic verification results

#### Example 2: Free-Form Chat with Verification

1. In **"💬 Chat & Prove"** tab
2. Enable **"🔍 Enable Lean4 Verification"**
3. Type a custom prompt (e.g., "Prove that 1 + 1 = 2 in Lean4")
4. Generate response
5. Any Lean code in the response will be extracted and verified

#### Example 3: Normal Chat (No Verification)

1. In **"💬 Chat & Prove"** tab
2. Keep **"🔍 Enable Lean4 Verification"** disabled
3. Chat normally with the model
4. No verification overhead

### Generation Parameters

**Basic Parameters:**
- **Max New Tokens** (16-512): Maximum response length
- **Diffusion Steps** (8-512): Number of diffusion iterations
  - Fewer steps = faster but coarser
  - More steps = slower but more refined
  - Recommended: 128 for quality, 32-64 for speed

**Sampling Parameters:**
- **Temperature** (0.0-1.0): Randomness in generation
  - 0.0 = deterministic (best for proofs)
  - 0.2-0.5 = slight variation
  - 0.7+ = creative/diverse outputs
- **Top-p** (0.0-1.0): Nucleus sampling (default: 0.95)
- **Top-k** (0-100): Top-k sampling (0 = disabled)

**Diffusion-Specific:**
- **Algorithm**: Remasking strategy
  - `entropy`: Based on token entropy (recommended)
  - `topk_margin`: Based on confidence margin
  - `maskgit_plus`: Based on top-1 confidence
  - `origin`: Random order
- **Algorithm Temperature** (0.0-1.0): Randomness in remasking (default: 0.1)

**Visualization:**
- **Visualization Delay** (0.0-0.5s): Update rate for diffusion visualization
  - Lower = smoother but more GPU overhead
  - Higher = choppier but faster

## Technical Details

### Architecture

**Model Loading:**
- Model: `Dream-org/Dream-v0-Instruct-7B`
- Precision: `bfloat16`
- Device: CUDA (automatic GPU detection)

**Lean Verification:**
- REPL: Built in `/home/riyaz/miniF2F-lean4`
- Command: `lake exe repl` with project context
- Headers: Automatic loading of `MiniF2F.Minif2fImport`
- Timeout: 30 seconds per proof
- Reusable: Single REPL instance per session

**Dataset:**
- Source: `eval/data/minif2f_lean4.jsonl`
- Problems: 244 validation set
- Sources: AIME, AMC, IMO, MATHD, ALGEBRA, INDUCTION, NUMBERTHEORY

### Code Structure

```
app_lean.py
├── Model & Tokenizer Loading
├── miniF2F Dataset Loader
│   ├── load_minif2f_dataset()
│   ├── get_problems_by_source()
│   ├── get_problem_by_id()
│   └── format_problem_choices()
├── Lean Code Extraction
│   └── extract_lean_code()
├── Lean Verification
│   ├── LeanVerifier class
│   │   ├── initialize()
│   │   ├── verify_proof()
│   │   └── close()
│   └── Global verifier instance
├── Generation Functions
│   ├── dream_generate_with_visualization()
│   └── bot_response_generator() [with verification]
├── UI Event Handlers
│   ├── user_message_submitted()
│   ├── load_selected_problem()
│   └── load_problem_as_prompt()
└── Gradio Interface
    ├── Tab 1: Chat & Prove
    └── Tab 2: Lean4 Problems
```

### Dependencies

Required packages (already in environment):
- `torch==2.5.1`
- `transformers==4.46.2`
- `gradio` (latest)
- `accelerate` (for multi-GPU)

Additional files:
- `eval/lean4_verifier.py` - REPL wrapper
- `eval/data/minif2f_lean4.jsonl` - Problem dataset
- `/home/riyaz/miniF2F-lean4` - Lean project with REPL

## Performance Notes

### Generation Speed
- **GPU**: H100 (81GB VRAM)
- **Typical latency**:
  - 64 tokens, 16 steps: ~2-3 seconds
  - 128 tokens, 128 steps: ~10-15 seconds
  - 512 tokens, 512 steps: ~60-90 seconds

### Verification Speed
- **Headers loading**: ~2-3 seconds (once per session)
- **Proof verification**: ~0.3-2 seconds per proof
- **Failures**: Faster (typically <0.5s)

### Recommended Settings

**For Fast Exploration:**
```
Max Tokens: 64
Steps: 16
Temperature: 0.0
Algorithm: entropy
```

**For Quality Proofs:**
```
Max Tokens: 128-256
Steps: 128
Temperature: 0.0
Algorithm: entropy
```

**For Creative/Diverse Outputs:**
```
Max Tokens: 128
Steps: 64-128
Temperature: 0.5-0.7
Algorithm: entropy
```

## Troubleshooting

### Model Won't Load
- Check GPU memory: `nvidia-smi`
- Verify HuggingFace cache: `~/.cache/huggingface`
- Try CPU mode (slow): Remove `.to(device)` or set `device='cpu'`

### REPL Errors
- Verify REPL is built: `cd /home/riyaz/miniF2F-lean4 && lake build repl`
- Check project path in code: `LEAN_PROJECT_PATH`
- Test manually: `lake exe repl` from miniF2F-lean4 directory

### Verification Always Fails
- Check "Current Problem" field is populated
- Ensure problem was loaded from Tab 2
- Verify Lean code syntax (must be valid Lean4)
- Check error messages in verification panel

### Gradio Share Link Issues
- Firewall/network restrictions
- Use `share=False` for local-only access
- Use `server_name="0.0.0.0"` for LAN access

## Comparison: app.py vs app_lean.py

| Feature | app.py (Original) | app_lean.py (Enhanced) |
|---------|-------------------|------------------------|
| Chat Interface | ✅ | ✅ |
| Diffusion Visualization | ✅ | ✅ (in accordion) |
| Generation Parameters | ✅ | ✅ (enhanced UI) |
| Lean4 Verification | ❌ | ✅ |
| miniF2F Problem Browser | ❌ | ✅ |
| Problem Loading | ❌ | ✅ |
| Auto Code Extraction | ❌ | ✅ |
| Verification Status Badges | ❌ | ✅ |
| Two-Tab Interface | ❌ | ✅ |
| Custom CSS Styling | Basic | Enhanced |
| Documentation | Basic | Comprehensive |

## Future Enhancements

Potential improvements:
- [ ] Save/load chat sessions
- [ ] Export verification reports
- [ ] Multi-proof comparison view
- [ ] Interactive proof editing
- [ ] Problem difficulty filtering
- [ ] Performance metrics dashboard
- [ ] Custom problem upload
- [ ] Batch verification mode

## License & Credits

- **Dream Model**: [DreamLM Team](https://huggingface.co/Dream-org)
- **miniF2F Dataset**: [OpenAI/CMU](https://github.com/yangky11/miniF2F-lean4)
- **Lean REPL**: [leanprover-community](https://github.com/leanprover-community/repl)
- **Gradio**: [Gradio Team](https://www.gradio.app/)

---

**Happy theorem proving! 🎓✨**
