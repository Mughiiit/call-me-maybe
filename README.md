*This project has been created as part of the 42 curriculum by aed-daif.*

# Call Me Maybe

A constrained decoding system that translates natural language prompts into
valid JSON function calls using a small language model (Qwen/Qwen3-0.6B).

## Description

Traditional approaches to extracting structured data from LLMs rely on prompting
and hoping the model produces valid JSON. This project takes a different
approach: **constrained decoding** drives generation token by token, so the JSON
structure is imposed by the program rather than left to the model.

The system reads natural language queries like "What is the sum of 2 and 3?" and
produces structured function calls like
`{"name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}`.

## Instructions

### Setup

```bash
# Install dependencies (creates .venv from uv.lock)
make install

# Run the system on data/input/, writing to data/output/
make run

# Run with custom paths
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json

# Lint (flake8 + mypy with the mandatory flags)
make lint
make lint-strict   # optional, stricter mypy

# Debug under pdb
make debug

# Remove __pycache__ and .mypy_cache
make clean
```

The `Makefile` exports `UV_CACHE_DIR=/goinfre/$USER/.cache/uv` and
`HF_HOME=/goinfre/$USER/.cache/huggingface` for every target, because `/home` on
a 42 machine is too small to hold the uv cache and the model weights. Both use
`?=`, so exporting your own values in the shell overrides them:

```bash
export HF_HOME=/somewhere/else/huggingface
```

On the first run the model (~1.5 GB) is downloaded into `HF_HOME`; later runs
read it from that cache.

Lint scope is configured in two places: `.flake8` and the `[tool.mypy]` section
of `pyproject.toml`. Both exclude `.venv/`, `llm_sdk/` and `moulinette/`, since
only the code under `src/` is ours to fix.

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

Supported parameter types are `number`, `integer`, `string` and `boolean`.

**Prompts** (`data/input/function_calling_tests.json`):
```json
[
  {"prompt": "What is the sum of 2 and 3?"}
]
```

Both files are validated with pydantic. A missing file, invalid JSON, a JSON
document that is not an array, or an entry that does not match the schema stops
the program with a one-line message and exit status 1 — never a traceback.

### Output Format

Results are written to `data/output/function_calling_results.json` (the
directory is created if needed), one object per input prompt, in input order:
```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  }
]
```

Values are cast to the type declared in the definition: `number` becomes a
float, `integer` an int, `boolean` a bool, everything else a string.

## Algorithm: Constrained Decoding

### Overview

At each generation step where the model is consulted, the algorithm:
1. Gets **logits** from the LLM — a score for each of the ~151,000 tokens in the
   vocabulary
2. Builds the set of token IDs that are **valid** at this position
3. Reads the logits of those tokens only, ignoring every other score — the same
   effect as masking the rest to negative infinity
4. Picks the token with the **highest remaining logit** (greedy argmax)
5. Appends the token and repeats

The vocabulary is loaded once at startup from the file returned by
`get_path_to_vocab_file()`, and `VocabManager` indexes it both ways
(id → text, text → id) so each step is a lookup rather than a scan.

### Two Types of Tokens

**Forced tokens:** JSON structure is emitted deterministically without
consulting the LLM. This includes `{"name": "`, `", "parameters": {`, parameter
keys, colons, commas, and the closing `}}`. The model is never given the
opportunity to break the structure.

**Constrained LLM tokens:** the model chooses, but only from a restricted set:
- **Function name:** the model picks among tokens that extend the text so far
  toward at least one known function name. As soon as a single candidate
  remains, the rest of the name is forced, so the emitted name is always one of
  the defined functions.
- **Number values:** restricted to tokens made only of digits, `.` and `-`,
  plus the terminator tokens (`,` `}` `}}`) that end the value.
- **String values:** the model picks freely from the vocabulary; the value ends
  at the first token containing a `"`, which closes the string. See
  *Known limitations* — this is the weakest part of the constraint set.
- **Boolean values:** restricted to the tokens that begin `True` or `False`.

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

Only **3 of ~18 tokens** required the LLM. The rest were deterministic.

### Fallback Behaviour

Two fallbacks can appear in the output, and both are deliberate:

- **`fn_unknown`** is injected into the function list at startup and offered to
  the model as an explicit escape hatch for a request that matches no function
  or that does not supply every argument a function needs. Giving the model
  somewhere to go is more reliable than letting it force a wrong call.
- **`"name": "error"`** with empty parameters is written if generation itself
  raises for a prompt. The run continues to the next prompt, so one bad prompt
  cannot lose the whole output file.

Neither name exists in `functions_definition.json`, so an evaluator that calls
the produced name will reject them — that is intended: they signal "no answer"
rather than a wrong answer.

## Design Decisions

1. **Class-based decoder over standalone functions:** `ConstrainedDecoder`
   precomputes token sets (number tokens, terminators) at initialisation,
   avoiding redundant computation across prompts.

2. **Greedy decoding (argmax) over sampling:** deterministic and reproducible,
   so the same input always yields the same output — which makes failures
   debuggable.

3. **`model.encode()` for structural token sequences:** rather than looking up
   individual tokens, the model's own tokenizer produces the token sequence for
   fixed JSON fragments. This handles multi-token keys such as `source_string`
   correctly at any length.

4. **Prefix matching for function names:**
   `VocabManager.get_prefix_matching_tokens()` finds every token that continues
   toward at least one valid function name, so the name cannot go off the rails.

5. **`vocab.json` parsed directly:** faster at startup than calling
   `model.decode()` once per token, with a small byte-to-unicode table for the
   markers the tokenizer uses for space, newline, tab and carriage return.

6. **Chat template in the prompt:** the SDK model is instruct-tuned, so the
   request is wrapped in the Qwen `<|im_start|>` template with an empty
   `<think>` block, and the prompt ends exactly where the JSON begins.

7. **`sys.exit(1)` for I/O errors:** a clear message rather than a stack trace.

8. **pydantic everywhere:** definitions, prompts and results all pass through
   models, so a schema problem surfaces at the boundary, not mid-generation.

## Performance Analysis

Measured on a 42 lab machine (CPU inference, warm model cache), 11 prompts per
run:

- **Model loading:** ~10 s from a warm `HF_HOME` cache; the first run also
  downloads ~1.5 GB
- **Full run:** 1 min 55 s for the five provided functions; 2 min 27 s for a
  heavier set with more string parameters — both well inside the 5-minute budget
- **Per prompt:** ~10 s on average, dominated by one full forward pass per
  LLM-chosen token
- **Token efficiency:** most emitted tokens are forced and cost no inference at
  all; only function names and parameter values consult the model
- **Memory:** ~1.2 GB for the model, plus ~50 MB for the vocabulary indexes

The bottleneck is that every constrained token calls
`get_logits_from_input_ids()` on the whole prefix, with no KV cache reuse
between steps. Caching or batching is the obvious next optimisation.

**Accuracy:** 11/11 correct function selection and argument extraction on the
provided prompt set. On extra function sets built for testing (integer
arguments, file paths, SQL strings, templates containing quotes), function
selection and numeric extraction stayed correct while string extraction hit the
limits below.

## Known Limitations

Documented honestly, since they are the parts a reviewer will find:

1. **Double quotes inside a string value cannot be produced.** A value ends at
   the first token containing `"`, so a request for `Say "hello"` comes back
   with single quotes. Emitting `\"` requires escape-aware string generation.
2. **String generation is not escape-constrained.** Every vocabulary token is
   offered, including 395 tokens containing a backslash and several thousand
   containing raw control characters. If one is chosen, `json.loads` rejects the
   result and the parameters fall back to `{}` instead of raising.
3. **The number token set is coarse.** Tokens such as `----` or `....` are made
   only of `-` and `.`, so they pass the filter; a proper numeric state machine
   (optional sign, digits, at most one dot) would exclude them. For `integer`
   parameters, `.` should not be allowed at all.
4. **Long literals can lose a character.** Greedy argmax sometimes drops a
   leading `/` in a path or an interior space in a long quoted string.
5. **`array` and `object` parameter types are not implemented** (they emit the
   literal string `"unknown"`), and enumerated/restricted value sets are not
   enforced.

## Challenges

1. **Tokenization mismatches:** the vocabulary file uses special Unicode
   characters (for example U+0120 for a space). Getting that mapping right was
   critical for correct token lookup.

2. **Multi-token values:** a number like `265` is several digit tokens. The
   generation loop has to handle arbitrary-length values and detect the end of
   the value rather than assuming one token.

3. **String termination:** deciding when the model wants to end a string means
   watching for the closing quote inside the chosen token and splitting the
   token text at it.

4. **Function name disambiguation:** `fn_get_square_root` and `fn_greet` share
   the prefix `fn_g`, so prefix matching has to narrow candidates token by
   token instead of committing early.

5. **Negative numbers:** the minus sign is part of the allowed number token
   set, so the model has to select it as the first token of the value. Greedy
   decoding does not always do so, which is the one numeric case still worth
   hardening.

6. **Instruct-tuned model, completion-style use:** a plain completion prompt
   scored noticeably worse at choosing the fallback function than the same rules
   inside the chat template, which is why the template is used.

## Testing Strategy

- **End-to-end run:** `make run` over the provided prompts, then check that the
  output file parses, has one entry per prompt in input order, contains exactly
  the keys `prompt`, `name`, `parameters`, and that every value has the type its
  definition declares.
- **Independent validation:** the produced arguments are fed to real Python
  implementations of the functions and the returned values are compared against
  the expected results, which catches near-misses (a dropped space or slash)
  that a schema check alone would pass.
- **Error paths:** run against a missing file, a file containing invalid JSON, a
  JSON object instead of an array, and an entry missing the `prompt` key —
  each must exit with a clear message and no traceback.
- **Edge cases exercised:** multi-digit and decimal numbers, negative numbers,
  integer-typed arguments, multi-word strings, paths, quoted SQL, regex
  patterns, and functions with three parameters.
- **Static checks:** `make lint` (flake8 clean, mypy clean with the mandatory
  flags) on every change.

A packaged `pytest` suite is not included in the repository yet; the checks
above are run manually.

## Example Usage

```bash
$ make run

Loading model...

Model loaded.

~ Processing [1/11]: What is the sum of 2 and 3?
  → fn_add_numbers

~ Processing [2/11]: What is the sum of 265 and 345?
  → fn_add_numbers

~ Processing [3/11]: Greet shrek
  → fn_greet
...
Results saved to data/output/function_calling_results.json
```

## Resources

- [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) — the language model
  behind the SDK
- [Grammar-Constrained Decoding for Structured NLP Tasks](https://arxiv.org/abs/2307.09702)
  — the technique this project implements by hand
- [Qwen chat template / prompt format](https://qwen.readthedocs.io/) — the
  `<|im_start|>` structure used by `prompt_builder`
- [JSON specification (RFC 8259)](https://www.rfc-editor.org/rfc/rfc8259) — the
  escaping and number grammar rules the decoder has to respect
- [pydantic documentation](https://docs.pydantic.dev/) — validation models
- [mypy](https://mypy.readthedocs.io/) and
  [flake8](https://flake8.pycqa.org/) — the static checks wired into `make lint`

### Use of AI

An AI assistant (Claude) was used for:

- **Research and explanation:** understanding how byte-level BPE vocabularies
  represent spaces and control characters, and how logit masking relates to
  grammar-constrained decoding.
- **Review:** auditing the project against the subject and the evaluation
  sheet — this surfaced the string-escaping and number-token weaknesses listed
  under *Known limitations*, the missing lint configuration, and the mypy
  errors.
- **Configuration and documentation:** drafting the flake8/mypy scoping, the
  `Makefile` cache exports, and the wording of this README.

The decoding algorithm, the prompt design and the debugging of generation
behaviour are mine; every AI suggestion that reached the code was read, tested
with `make run` and `make lint`, and is explainable during the defence.
