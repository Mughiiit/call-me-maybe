*This project has been created as part of the 42 curriculum.*

# Call Me Maybe

A constrained decoding system that translates natural language prompts into
guaranteed-valid JSON function calls using a small language model (Qwen/Qwen3-0.6B).

## Description

Traditional approaches to extracting structured data from LLMs rely on prompting
and hoping the model produces valid JSON. This project takes a fundamentally different
approach: **constrained decoding** forces the model to produce valid JSON at every
single token, making invalid output structurally impossible.

The system reads natural language queries like "What is the sum of 2 and 3?" and
produces structured function calls like `{"name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}`.

## Instructions

### Setup

```bash
# On 42 machines, set cache directories first:
export UV_CACHE_DIR=/goinfre/$USER/.cache/uv
export HF_HOME=/goinfre/$USER/.cache/huggingface

# Install dependencies
make install

# Run the system
make run

# Run with custom paths
uv run python -m src --functions_definition path/to/functions.json --input path/to/prompts.json --output path/to/results.json

# Lint
make lint

# Debug
make debug
```

### Input Format

**Function definitions** (`data/input/functions_definition.json`):
```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
    "returns": {"type": "number"}
  }
]
```

**Prompts** (`data/input/function_calling_tests.json`):
```json
[
  {"prompt": "What is the sum of 2 and 3?"}
]
```

### Output Format

Results are written to `data/output/function_calling_results.json`:
```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  }
]
```

## Algorithm: Constrained Decoding

### Overview

At each token generation step, the algorithm:
1. Gets **logits** from the LLM — a score for each of the ~151,000 tokens in the vocabulary
2. Determines which tokens are **valid** given the current position in the JSON structure
3. Sets logits of invalid tokens to **-infinity** (masking)
4. Picks the token with the **highest remaining logit** (greedy argmax)
5. Appends the token and repeats

### Two Types of Tokens

**Forced tokens (~80% of output):** JSON structure is emitted deterministically without
consulting the LLM. This includes `{"name": "`, `", "parameters": {`, parameter keys,
colons, commas, and the closing `}}`.

**Constrained LLM tokens (~20%):** The model chooses, but only from valid options:
- **Function name:** After forcing the `fn` prefix, the model picks from tokens that
  are valid prefixes of known function names. Once only one function remains possible,
  the rest is forced.
- **Number values:** Constrained to digits, decimal points, and minus signs. A terminator
  token (comma or closing brace) signals the end.
- **String values:** Any token not containing a double quote. The closing `"` token
  signals the end of the string.

### Token-by-Token Walkthrough

For the prompt "What is the sum of 2 and 3?":

```
FORCED:  {"          ← JSON opening
FORCED:  name        ← key
FORCED:  ":          ← separator
FORCED:   "          ← space + opening quote for value
FORCED:  fn          ← all function names start with this
LLM:     _add        ← model picks from [_add, _g, _reverse, _get, _sub]
FORCED:  _numbers    ← only fn_add_numbers matches, force the rest
FORCED:  ",          ← close name value, comma
FORCED:   "          ← space + opening quote
FORCED:  parameters  ← key
FORCED:  ":          ← separator
FORCED:   {          ← open parameters object
FORCED:  "a":        ← first parameter key
FORCED:  (space)     ← before number value
LLM:     2           ← model picks digit, constrained to number tokens
FORCED:  , "b":      ← comma, second parameter key
FORCED:  (space)     ← before number value
LLM:     3           ← model picks digit
FORCED:  }}          ← close both objects
```

Result: `{"name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}}`

Only **3 out of ~18 tokens** required the LLM. The rest were deterministic.

## Design Decisions

1. **Class-based decoder over standalone functions:** The `ConstrainedDecoder` class
   precomputes token sets (number tokens, safe string tokens) at initialization, avoiding
   redundant computation across multiple prompts.

2. **Greedy decoding (argmax) over sampling:** Deterministic and reproducible. For
   function selection, greedy is sufficient since the model has strong preferences.

3. **model.encode() for structural token sequences:** Rather than manually looking up
   individual tokens, we use the model's own tokenizer to get correct token sequences
   for structural JSON strings. This handles multi-token keys correctly.

4. **Prefix matching for function names:** The `VocabManager.get_prefix_matching_tokens()`
   method finds all tokens that continue toward at least one valid function name.
   Once only one function remains possible, the rest is forced deterministically.

5. **Pre-computed token sets:** Number tokens and safe string tokens are computed once
   at startup, not per generation step. This avoids scanning 151k tokens repeatedly.

6. **vocab.json with manual character decoding:** Faster than calling `model.decode()`
   per token at startup. The byte-to-unicode mappings handle special characters.

7. **sys.exit(1) for I/O errors:** Clean exit with a message rather than stack traces.

## Performance Analysis

- **Model loading:** ~5-10 seconds (one-time cost, includes downloading on first run)
- **Per-prompt generation:** ~1-3 seconds depending on parameter count
  - Simple functions (fn_add_numbers): ~1s (few LLM calls)
  - Complex functions (fn_substitute_string_with_regex): ~3s (3 string parameters)
- **Token efficiency:** ~80% of output tokens are forced (no LLM computation needed)
- **Memory:** The model uses ~1.2GB. Vocabulary structures add ~50MB.

The main bottleneck is the LLM forward pass for each constrained token. Each call to
`get_logits_from_input_ids()` runs the full model. With ~3-10 LLM calls per prompt and
11 prompts, total inference time is approximately 30-60 seconds.

## Challenges

1. **Tokenization mismatches:** The vocabulary file uses special Unicode characters
   (e.g., U+0120 for space). Getting the character mapping right was critical for
   correct token lookup.

2. **Multi-token values:** Numbers like "265" tokenize as three separate digit tokens.
   The generation loop must handle arbitrary-length sequences with proper termination.

3. **String termination:** Detecting when the model wants to end a string value requires
   including the closing quote in the allowed token set and watching for it.

4. **Function name disambiguation:** When multiple function names share a common prefix
   (e.g., fn_get_square_root and fn_greet both start with fn_g), the prefix matching
   must correctly narrow down options token by token.

5. **Parameter key encoding:** Keys like "source_string" span multiple tokens. Using
   `model.encode()` for structural sequences ensures correct tokenization regardless
   of key length.

## Testing Strategy

- **Unit tests for VocabManager:** Verify special character decoding matches
  `model.decode()` output, prefix matching returns correct token sets, digit/number
  token sets are complete.
- **Integration tests:** Run the full pipeline on the provided test prompts and
  validate output JSON structure and types.
- **Manual verification:** Walk through token-by-token generation for specific
  prompts to verify forced vs. LLM-chosen tokens.
- **Edge cases:** Multi-digit numbers, multi-word strings, functions with many
  parameters, regex patterns.

Run tests:
```bash
uv run python experiments/test_vocab_manager.py
make run  # Full integration test with all 11 prompts
```

## Example Usage

```bash
$ make run
Loading model...
Model loaded.
Processing [1/11]: What is the sum of 2 and 3?
  → fn_add_numbers
Processing [2/11]: What is the sum of 265 and 345?
  → fn_add_numbers
Processing [3/11]: Greet shrek
  → fn_greet
...
Results saved to data/output/function_calling_results.json
```

## Resources

- [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) — The language model
- [Constrained Decoding](https://arxiv.org/abs/2307.09702) — Grammar-constrained decoding for structured NLP tasks
- AI tools (Claude) were used for research, code review, and documentation assistance
