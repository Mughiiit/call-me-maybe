# Call Me Maybe — Complete Project Brief

## Project Overview

Build a system that translates natural language prompts into structured function calls
using constrained decoding with a small LLM (Qwen/Qwen3-0.6B).

Input: "What is the sum of 2 and 3?"
Output:
```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2.0, "b": 3.0}
}
```

The system must guarantee 100% valid JSON output using constrained decoding —
NOT by prompting the model and hoping for valid JSON.

---

## How It Works

1. Read prompts from input JSON file
2. Read available function definitions from JSON file
3. For each prompt, use the LLM with constrained decoding to:
   a. Select which function to call (LLM decides, constrained to valid names)
   b. Extract parameters with correct types (LLM generates values, constrained by type)
4. Output results as a JSON array

### Constrained Decoding Algorithm

At each token generation step:
1. Get logits from the LLM (one score per vocabulary token, ~151k values)
2. Determine which tokens are valid given current position in the JSON schema
3. Set logits of invalid tokens to -infinity
4. Pick the token with the highest remaining logit (greedy/argmax)
5. Append to generated sequence, repeat

Most of the JSON is FORCED (emitted deterministically without consulting the LLM).
The LLM only decides: which function name, and what parameter values.

### Generation Walkthrough for "What is the sum of 2 and 3?"

```
FORCED:  {"           (token 4913)
FORCED:  name         (token 606)
FORCED:  ":           (token 788)
FORCED:   "           (token 330)
FORCED:  fn           (token 8822)
LLM:     _add         (token 2891) ← LLM picks from [_add, _g, _reverse, _get, _sub]
FORCED:  _numbers     (token 32964) ← determined once _add was picked
FORCED:  ",           (token 497)
FORCED:   "           (token 330)
FORCED:  parameters   (token 13786)
FORCED:  ":           (token 788)
FORCED:   {           (token 314)
FORCED:  "a           (tokens for "a)
FORCED:  ":           (token 788)
FORCED:   (space)
LLM:     2            (token 17) ← constrained to digit/number tokens
FORCED:  ,            (comma — more params coming)
FORCED:   "b          (tokens for "b)
FORCED:  ":           (token 788)
FORCED:   (space)
LLM:     3            (token 18) ← constrained to digit/number tokens
FORCED:  }}           (token 3417) ← last param, close both braces
```

---

## LLM SDK Reference

The SDK is in `llm_sdk/` directory. Class: `Small_LLM_Model`

```python
from llm_sdk import Small_LLM_Model
model = Small_LLM_Model()  # loads Qwen/Qwen3-0.6B
```

### Methods:

**encode(text: str) → torch.Tensor**
- Returns 2D tensor shape [1, num_tokens]
- To get list[int]: `model.encode("hello")[0].tolist()`

**decode(ids: Tensor | list[int]) → str**
- Converts token IDs back to text

**get_logits_from_input_ids(input_ids: list[int]) → list[float]**
- THE core method. Takes list[int], returns ~151k float scores
- Higher score = model thinks token more likely to come next
- Use numpy: `np.array(logits)` then mask and argmax

**get_path_to_vocab_file() → str**
- Returns path to vocab.json: maps token_text → token_id
- Special characters: Ġ (U+0120) = space, Ċ (U+010A) = newline, č (U+010D) = \r, ĉ (U+0109) = \t

**get_path_to_tokenizer_file() → str**
- Full tokenizer config JSON

**get_path_to_merges_file() → str**
- BPE merge rules

---

## Key Discoveries from SDK Exploration

### Tokenization of function names:
```
fn_add_numbers    → [8822, 2891, 32964]     = ["fn", "_add", "_numbers"]
fn_greet          → [8822, 1889, 3744]      = ["fn", "_g", "reet"]
fn_reverse_string → [8822, 43277, 3904]     = ["fn", "_reverse", "_string"]
fn_get_square_root→ [8822, 3062, 39794, 12993] = ["fn", "_get", "_square", "_root"]
fn_substitute_string_with_regex → [8822, 5228, 7660, 3904, 6615, 41832] = ["fn", "_sub", "stitute", "_string", "_with", "_regex"]
```

ALL function names share first token "fn" (8822).
The SECOND token is unique per function: _add, _g, _reverse, _get, _sub.
Once the second token is picked, the rest is determined.

### JSON structure tokenization:
```
'{"name": "'           → [4913, 606, 788, 330]     = ['{"', 'name', '":', ' "']
'", "parameters": {'   → [497, 330, 13786, 788, 314] = ['",', ' "', 'parameters', '":', ' {']
'}}'                   → [3417]                      = ['}}']
```

### Vocabulary stats:
- Total tokens: 151,643
- Pure digit tokens: 10 (tokens 15-24 for digits 0-9)
- Token 8 = ')'  Token 9 = '*'  etc. (basic ASCII maps directly)
- Ġ in vocab.json represents a leading space

### Free generation test:
When asked "What is the sum of 2 and 3? Respond with JSON only:"
Model produced: { "sum": 5, "result": 5 } — WRONG schema, demonstrates need for constrained decoding.

---

## Input Files

### data/input/function_calling_tests.json
```json
[
  {"prompt": "What is the sum of 2 and 3?"},
  {"prompt": "What is the sum of 265 and 345?"},
  {"prompt": "Greet shrek"},
  {"prompt": "Greet john"},
  {"prompt": "Reverse the string 'hello'"},
  {"prompt": "Reverse the string 'world'"},
  {"prompt": "What is the square root of 16?"},
  {"prompt": "Calculate the square root of 144"},
  {"prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS"},
  {"prompt": "Replace all vowels in 'Programming is fun' with asterisks"},
  {"prompt": "Substitute the word 'cat' with 'dog' in 'The cat sat on the mat with another cat'"}
]
```

### data/input/functions_definition.json
```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
    "returns": {"type": "number"}
  },
  {
    "name": "fn_greet",
    "description": "Generate a greeting message for a person by name.",
    "parameters": {"name": {"type": "string"}},
    "returns": {"type": "string"}
  },
  {
    "name": "fn_reverse_string",
    "description": "Reverse a string and return the reversed result.",
    "parameters": {"s": {"type": "string"}},
    "returns": {"type": "string"}
  },
  {
    "name": "fn_get_square_root",
    "description": "Calculate the square root of a number.",
    "parameters": {"a": {"type": "number"}},
    "returns": {"type": "number"}
  },
  {
    "name": "fn_substitute_string_with_regex",
    "description": "Replace all occurrences matching a regex pattern in a string.",
    "parameters": {
      "source_string": {"type": "string"},
      "regex": {"type": "string"},
      "replacement": {"type": "string"}
    },
    "returns": {"type": "string"}
  }
]
```

---

## Expected Output Format

File: data/output/function_calling_results.json

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  },
  {
    "prompt": "Greet shrek",
    "name": "fn_greet",
    "parameters": {"name": "shrek"}
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {"s": "hello"}
  }
]
```

Validation rules:
- Must be valid JSON (no trailing commas, no comments)
- Keys must match function definitions exactly
- All required arguments must be present
- Argument types must match (number → float/int, string → string)
- No extra keys allowed

---

## Project Architecture

```
call-me-maybe/
├── src/
│   ├── __init__.py
│   ├── __main__.py              # Entry point, CLI arg parsing
│   ├── models.py                # Pydantic models ✅ DONE
│   ├── io_handler.py            # File reading/writing ✅ DONE
│   ├── vocab_manager.py         # Vocabulary loading and lookup ✅ DONE
│   ├── prompt_builder.py        # Builds prompts for the LLM
│   ├── constrained_decoder.py   # Core: token-by-token constrained generation
│   └── json_state_machine.py    # Tracks JSON state, determines valid tokens (optional separate file)
├── llm_sdk/                     # Provided SDK package
│   ├── llm_sdk/
│   │   └── __init__.py          # Small_LLM_Model class
│   └── pyproject.toml
├── data/
│   ├── input/
│   │   ├── function_calling_tests.json
│   │   └── functions_definition.json
│   └── output/                  # Generated at runtime
├── experiments/                 # Test/exploration scripts (not submitted)
├── Makefile
├── pyproject.toml
├── README.md
└── tests/                       # Optional test files
```

---

## Files Already Implemented

### src/models.py ✅
Pydantic models: ParameterDefinition, FunctionDefinition, PromptEntry, FunctionCallResult

### src/io_handler.py ✅
Functions: load_json(), save_json() — with full error handling, sys.exit on failure

### src/vocab_manager.py ✅
VocabManager class with:
- id_to_text / text_to_id bidirectional mappings
- Special character decoding (Ġ→space, Ċ→newline, etc.)
- get_token_id(text) — exact match lookup
- get_token_text(token_id) — reverse lookup
- get_prefix_matching_tokens(generated_so_far, valid_targets) — core prefix matching
- get_number_tokens() / get_digit_tokens() — pre-computed token sets

**NOTE: vocab_manager.py needs testing. Run test_vocab_manager.py to verify special
character decoding matches model.decode() output. If mismatches are found, the
_decode_vocab_text function may need additional character mappings.**

---

## Files Still Needed

### src/prompt_builder.py
Build a prompt that gives the LLM enough context to choose the right function.
Should include function descriptions and the user's question.
Format TBD — experiment with what makes the model pick correctly.

### src/constrained_decoder.py
The core algorithm. Must implement:

1. **Force fixed tokens**: emit exact token sequences without consulting LLM
   - `{"name": "` → tokens [4913, 606, 788, 330]
   - `fn` → token 8822
   - After function name: `", "parameters": {` → tokens [497, 330, 13786, 788, 314]
   - Param keys forced based on function definition
   - Closing `}}` → token 3417

2. **Constrained LLM choice for function name**:
   - After forcing `fn`, constrain to tokens that are prefixes of valid function names
   - Use VocabManager.get_prefix_matching_tokens()
   - Continue constraining until function name is complete

3. **Constrained LLM choice for parameter values**:
   - Number type: constrain to digit tokens + decimal point + minus sign
   - String type: allow opening quote, then broad token set, then closing quote
   - Need to handle multi-token numbers (265 = three tokens: 2, 6, 5)
   - Need to handle when number/string ends (allow comma or closing brace)

4. **Generation loop**:
   ```python
   prompt_ids = model.encode(prompt_text)[0].tolist()
   generated_ids = []
   for each generation step:
       all_ids = prompt_ids + generated_ids
       logits = np.array(model.get_logits_from_input_ids(all_ids))
       allowed = state_machine.get_allowed_token_ids()
       logits[~allowed] = -np.inf
       next_token = int(np.argmax(logits))
       generated_ids.append(next_token)
       update state
   result_json = model.decode(generated_ids)
   ```

### src/__main__.py
Entry point. Must support CLI args:
```
uv run python -m src [--functions_definition <path>] [--input <path>] [--output <path>]
```
Default paths: data/input/functions_definition.json, data/input/function_calling_tests.json, data/output/function_calling_results.json

Wire together: load inputs → build prompt → run constrained decoder → save output

### Makefile
Required rules:
- install: `uv sync`
- run: `uv run python -m src`
- debug: `uv run python -m pdb -m src`
- clean: `rm -rf __pycache__ .mypy_cache`
- lint: `flake8 . && mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs`
- lint-strict (optional): `flake8 . && mypy . --strict`

### README.md
Must include (in English):
- First line italicized: "This project has been created as part of the 42 curriculum by <login>"
- Description section
- Instructions section
- Resources section (including AI usage disclosure)
- Algorithm explanation of constrained decoding
- Design decisions
- Performance analysis
- Challenges faced
- Testing strategy
- Example usage

---

## Technical Constraints

- Python 3.10+
- Type hints on everything (mypy must pass)
- flake8 compliance
- pydantic for all classes
- Docstrings (Google or NumPy style)
- Allowed: numpy, json, pydantic
- FORBIDDEN: huggingface, transformers, pytorch, outlines, dspy (in YOUR code — the SDK uses them internally)
- No private methods/attributes from llm_sdk
- No hardcoding solutions — input files may change during peer review
- Function selection must use the LLM, not heuristics
- All errors handled gracefully, never crash

---

## pyproject.toml (for 42 machine)

```toml
[project]
name = "call-me-maybe"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "numpy",
    "pydantic",
    "torch>=2.0.0",
    "transformers>=4.40.0",
    "huggingface-hub>=0.20.0",
    "llm-sdk",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src"]

[tool.uv.sources]
llm-sdk = { path = "llm_sdk", editable = true }
```

---

## Design Decisions to Defend During Eval

1. **General state machine (Approach A) over hardcoded sequences (Approach B)**: handles different function definitions at eval time
2. **Greedy decoding (argmax) over sampling**: deterministic, reproducible, simpler
3. **Pre-computed digit/number token sets**: avoids scanning 151k tokens per step
4. **Two-phase generation**: function name selection (constrained) then parameter generation (constrained by type)
5. **Forced tokens for structure, LLM tokens for content**: ~80% of output is deterministic
6. **vocab.json with manual character decoding over model.decode() per token**: faster startup
7. **sys.exit(1) over exceptions for I/O errors**: clean exit with message vs traceback

---

## Peer Eval Questions to Prepare For

1. What happens token by token for "Greet john"? Walk through the entire generation.
2. Why can't you just prompt the model for JSON without constrained decoding?
3. What's the difference between syntactic constraints and semantic constraints?
4. How do you handle a token that spans a boundary (e.g., token "umbers}" when you only need "umbers")?
5. What would you change to support a new type like "boolean"?
6. How does prefix matching work? Give an example.
7. What are logits and how do you mask them?
8. Could they ask you to add a new function during eval — how would your system handle it?

---

## Environment Setup (42 Machine)

```bash
# Set cache directories to goinfre
export UV_CACHE_DIR=/goinfre/$USER/.cache/uv
export HF_HOME=/goinfre/$USER/.cache/huggingface

# Add to ~/.zshrc for persistence
echo 'export UV_CACHE_DIR=/goinfre/$USER/.cache/uv' >> ~/.zshrc
echo 'export HF_HOME=/goinfre/$USER/.cache/huggingface' >> ~/.zshrc

# Install and run
cd /goinfre/$USER/call-me-maybe
uv sync
uv run python -m src
```
