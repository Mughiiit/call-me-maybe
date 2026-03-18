# Call Me Maybe — Complete Project Roadmap

---

## Part 1: Concepts You Must Understand Before Coding

### 1. Tokenization
**Why it matters**: The LLM doesn't see text — it sees numbers. "Hello" might become `[15496]` or `[13, 7592]` depending on the tokenizer. Your constrained decoder needs to know *exactly* what text each token ID maps to, because you'll be filtering tokens based on whether their text representation keeps the JSON valid.

**Key insight**: Tokens are NOT characters and NOT words. They're *subword units*. The token for `" fn"` (with a leading space) is different from `"fn"` (without). This distinction will bite you during constrained decoding if you're not careful.

### 2. Vocabulary mapping
**Why it matters**: The SDK gives you `get_path_to_vocabulary_json()` which returns a file mapping token IDs to their string representations. This is your **Rosetta Stone**. When you need to ask "which tokens could legally come next?", you'll scan this vocabulary and check each token's string against your JSON state machine.

**Key insight**: The vocabulary is ~150k entries. You need to preprocess it into efficient lookup structures (e.g., a dict from token_id to string, and reverse mappings for specific strings).

### 3. Logits
**Why it matters**: After the LLM processes your input, it outputs a vector of ~150k numbers — one per vocabulary token. Higher number = model thinks that token is more likely to come next. These are raw scores (logits), not probabilities.

**Key insight**: You don't need softmax or probability math. You just need to set the logits of *invalid* tokens to negative infinity (`-float('inf')`) and then pick the token with the highest remaining logit (`argmax`). That's greedy constrained decoding.

### 4. Greedy decoding vs sampling
**Why it matters**: There are two main ways to pick the next token: greedy (always pick highest logit) and sampling (pick randomly weighted by probabilities). For this project, **greedy is what you want** — it's deterministic and simpler. You constrain first, then argmax.

**Key insight**: Greedy + constraints = deterministic, valid output every time. No temperature, no top-k, no top-p needed.

### 5. Constrained decoding
**Why it matters**: This is the CORE of your project. Instead of hoping the LLM produces valid JSON, you *force* it to. At each generation step, you look at what you've generated so far, determine which tokens could legally continue the JSON, and mask everything else.

**Key insight**: You're building a state machine that tracks where you are in the JSON structure. Are we inside a string? Expecting a key? Expecting a comma? Each state determines which tokens are allowed.

### 6. JSON schema enforcement
**Why it matters**: You're not generating arbitrary JSON — you're generating JSON that matches a *specific schema*: `{"name": "<one of the function names>", "parameters": {<specific keys and types>}}`. Your constraints must enforce this exact structure.

**Key insight**: You can decompose the problem. For some parts (like the fixed key names), you can *force* specific tokens without even consulting the LLM. For other parts (like parameter values), you constrain to valid types and let the LLM choose the content.

### 7. Pydantic validation
**Why it matters**: The project requires all classes use pydantic. This gives you runtime type checking and validation for free.

**Key insight**: Define your data models (FunctionDefinition, FunctionCall, etc.) as pydantic BaseModel classes. Use them both for loading input and validating output.

### 8. Structured generation (the big picture)
**Why it matters**: Your project is a miniature version of what tools like Outlines and llama.cpp grammars do in production. Understanding the general pattern (grammar → state machine → token masking) helps you see the design space and debug issues.

**Key insight**: Production systems use formal grammars (like regular expressions or context-free grammars) compiled into finite state machines. You can take a simpler approach: a hand-crafted state machine specifically for your known JSON schema.

---

## Part 2: Architecture Design

### Directory structure

```
project_root/
├── src/
│   ├── __init__.py
│   ├── __main__.py              # Entry point, CLI arg parsing
│   ├── models.py                # Pydantic models (FunctionDef, FunctionCall, etc.)
│   ├── prompt_builder.py        # Builds the prompt for the LLM
│   ├── constrained_decoder.py   # The core: token-by-token generation with constraints
│   ├── json_state_machine.py    # Tracks JSON generation state, determines valid tokens
│   ├── vocab_manager.py         # Loads and indexes the vocabulary
│   └── io_handler.py            # File reading/writing with error handling
├── llm_sdk/                     # Provided package (copied here)
├── data/
│   ├── input/
│   │   ├── function_calling_tests.json
│   │   └── functions_definition.json
│   └── output/                  # Generated at runtime
├── Makefile
├── pyproject.toml
├── README.md
└── tests/                       # Your test files (not graded)
```

### Classes and responsibilities

**`FunctionDefinition`** (pydantic model)
- Holds: name, description, parameters (name → type), returns
- Purpose: Structured representation of each available function

**`FunctionCallResult`** (pydantic model)
- Holds: prompt, name, parameters
- Purpose: Represents one output entry

**`VocabManager`**
- Loads vocabulary JSON from SDK
- Builds: `id_to_token: dict[int, str]` and `token_to_id: dict[str, int]`
- Provides: `get_tokens_matching_prefix(prefix: str) -> list[int]`
- Purpose: Efficient token lookup for constrained decoding

**`PromptBuilder`**
- Takes a user prompt + function definitions
- Builds a carefully formatted prompt that tells the LLM what to do
- Purpose: Give the LLM enough context to choose the right function

**`JsonStateMachine`**
- Tracks current position in the JSON being generated
- States: OBJECT_START, KEY_NAME, COLON, VALUE_STRING, VALUE_NUMBER, COMMA, OBJECT_END, etc.
- Method: `get_allowed_token_ids(vocab_manager) -> list[int]`
- Purpose: The brain of constrained decoding — knows what's valid next

**`ConstrainedDecoder`**
- Orchestrates generation loop
- For each step: get logits → get allowed tokens → mask → argmax → append
- Stops when JSON is complete
- Purpose: The engine that drives token-by-token generation

**`IOHandler`**
- Reads input JSON files with error handling
- Writes output JSON
- Purpose: Clean separation of I/O concerns

---

## Part 3: The Constrained Decoding Algorithm (Design, Not Code)

This is the heart of your project. Here's how to think about it:

### The two-phase approach

**Phase A: Function selection (semi-constrained)**
1. Build a prompt like: "Given these functions: [descriptions], which function should be called for: [user prompt]? Respond with JSON: {"name": "...", "parameters": {...}}"
2. Force the output to start with `{"name": "`
3. At this point, only allow tokens that are prefixes of valid function names
4. Once the function name is complete, force `", "parameters": {`
5. Now you know WHICH function was selected, so you know the exact parameter schema

**Phase B: Parameter generation (tightly constrained)**
1. For each parameter key, force the exact key name (e.g., force `"a": `)
2. For the value, constrain based on type:
   - **number**: only allow digit tokens, decimal point, minus sign
   - **string**: allow `"` to open, then any text tokens, then `"` to close
3. Between parameters, force commas
4. Close with `}}`

### The masking operation (pseudocode thinking)

```
At each step:
  1. generated_so_far = all tokens generated
  2. logits = model.get_logits(prompt + generated_so_far)
  3. allowed = state_machine.get_allowed_token_ids()
  4. for every token_id in vocabulary:
       if token_id not in allowed:
         logits[token_id] = -infinity
  5. next_token = argmax(logits)
  6. append next_token to generated_so_far
  7. update state_machine with the new token's text
```

### Critical design decisions you'll face

1. **Token granularity problem**: The token `" fn_add"` might be a single token while `"fn"` and `"_add"` are separate tokens. When constraining to valid function names, you need to handle *partial matches* — a token is valid if its text is a prefix of any remaining valid completion.

2. **Forcing vs constraining**: For fixed structure (`{"name": "`, commas, colons), you don't need the LLM at all — just emit those tokens directly. Only use the LLM for *content* (function name choice, parameter values).

3. **String value termination**: When generating a string parameter value, how does the model know when to stop? You need to allow the closing `"` token at every step and let the model decide when the value is complete.

4. **Number parsing**: Numbers can span multiple tokens. `265` might tokenize as `["2", "65"]` or `["265"]`. Your constraints need to allow any valid continuation of a number.

5. **The vocabulary scanning bottleneck**: Checking 150k tokens per step is expensive. Pre-compute token groups (all tokens that start digits, all that are valid in strings, etc.) to speed this up.

---

## Part 4: Day-by-Day Plan

### Day 1 — Foundation: LLM Generation Internals (8 hours)

**Tasks:**
- Set up the project environment: `uv init`, install numpy and pydantic
- Copy `llm_sdk` into your project directory
- Run `uv sync` and verify it works
- Explore the SDK: call `encode()` on various strings, examine the token IDs
- Load the vocabulary JSON, understand its structure
- Call `get_logits_from_input_ids()` with a simple prompt
- Implement manual greedy decoding (no constraints): encode a prompt, get logits, argmax, append, repeat
- Watch the model generate free-form text

**Concepts to study:**
- What tokens look like (subword units, leading spaces, punctuation)
- How logits relate to next-token prediction
- The autoregressive loop (generate one token, feed it back, repeat)

**Deliverable:**
- A working script that takes a prompt and generates free-form text using the model
- Print each token as it's generated so you can see the process

**Testing:**
- Try different prompts and see what the model produces
- Try `encode("hello")` then `decode()` the result — do you get "hello" back?
- Look at what `encode('{"name":')` produces — how many tokens is it?

**Pitfalls:**
- The vocabulary JSON might use hex escape sequences for special characters — handle them
- Token IDs might be strings in the JSON, not ints — check the format
- The model might generate endlessly — add a max_tokens limit to your loop

---

### Day 2 — Vocabulary Deep Dive + Pydantic Models (8 hours)

**Tasks:**
- Build `VocabManager`: load vocab, create id→string and string→id dicts
- Explore the vocab: how many tokens start with `{`? With `"`? With digits?
- Build token prefix lookup: given a partial string, find all tokens whose text starts with it
- Create all pydantic models: `FunctionDefinition`, `FunctionCallResult`
- Write `IOHandler`: load both input files with proper error handling
- Parse the function definitions and understand their structure

**Concepts to study:**
- How BPE tokenizers create subword tokens
- Why the same character sequence might have different token IDs depending on context (leading spaces!)
- Pydantic validators and model configuration

**Deliverable:**
- `VocabManager` class with lookup methods
- All pydantic models
- Script that loads inputs and prints parsed function definitions

**Testing:**
- Look up the tokens for `{"name"` — is it one token or several?
- Find all tokens in the vocabulary that contain only digits
- Verify your pydantic models reject invalid input

**Pitfalls:**
- Some tokens have special Unicode characters (Ġ for space in some tokenizers)
- The vocab might index from 0 or from some other start
- Some tokens are special (BOS, EOS, PAD) — understand which ones matter

---

### Day 3 — Prompt Engineering + First Constrained Steps (8 hours)

**Tasks:**
- Build `PromptBuilder`: format function definitions + user prompt into an LLM prompt
- Test with free generation: does the model attempt to produce JSON? (It probably won't reliably)
- Implement the simplest constraint: force the output to start with `{`
- Then force `{"name": "` — just emit these tokens directly without the LLM
- Implement function name selection: after `{"name": "`, let the LLM choose from valid function names only
- Build the token filtering logic: for a given set of allowed strings, find which tokens are valid

**Concepts to study:**
- How prompt format affects model behavior (instruction format, few-shot examples)
- Prefix matching: token `"fn_add_numbers"` is valid if you haven't committed to a function yet, but `"fn_greet"` is also valid
- The difference between "forcing" a token and "constraining" to a set

**Deliverable:**
- `PromptBuilder` that creates good prompts
- Code that generates `{"name": "<correct_function>"` with the function chosen by the LLM but constrained to valid options

**Testing:**
- For "What is the sum of 2 and 3?", does the model pick `fn_add_numbers`?
- For "Greet shrek", does it pick `fn_greet`?
- Try an ambiguous prompt — what happens?

**Pitfalls:**
- The function name might not be a single token — `fn_add_numbers` could be 3-4 tokens
- Leading space tokens: `" fn"` vs `"fn"` — which one comes after `"`?
- Don't forget: you need to constrain at EACH token of the function name, not just the first

---

### Day 4 — Full JSON State Machine (8 hours)

**Tasks:**
- Design and implement `JsonStateMachine`
- Handle all states: after function name → force `", "parameters": {` → for each param key/value → close braces
- Implement parameter value generation:
  - Number values: constrain to digits, decimal, minus
  - String values: constrain to opening `"`, then free text, then closing `"`
- Handle multi-parameter functions (commas between params)
- Wire everything together in `ConstrainedDecoder`

**Concepts to study:**
- Finite state machines and state transitions
- How to track "where are we in the JSON" as a state variable
- The difference between syntactic constraints (valid JSON) and semantic constraints (correct schema)

**Deliverable:**
- Working `ConstrainedDecoder` that produces valid JSON for at least the addition function
- End-to-end: prompt in → valid JSON out

**Testing:**
- "What is the sum of 2 and 3?" → `{"name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}`
- Verify the output is parseable with `json.loads()`
- Check that parameter types match (numbers are numbers, not strings)

**Pitfalls:**
- Number generation: when should you stop generating digits? You need to allow `}` and `,` as legal next tokens
- The model might want to add spaces in unexpected places — decide if you allow optional whitespace
- Multi-token values: `345` might be `["3", "45"]` or `["345"]` — both should work

---

### Day 5 — All Function Types + Edge Cases (8 hours)

**Tasks:**
- Handle all 5 functions (add, greet, reverse, sqrt, substitute)
- Handle the regex function (3 parameters, one is a regex pattern)
- Test with ALL provided test prompts
- Add robust error handling everywhere
- Handle edge cases: what if the model can't determine the function? What if parameter extraction fails?
- Implement the output file writer

**Concepts to study:**
- String escaping in JSON (quotes inside strings, backslashes)
- Regex patterns as string values
- Graceful degradation: what to do when constrained decoding gets stuck

**Deliverable:**
- System that handles ALL 11 test prompts correctly
- Output file matches expected format exactly
- Error handling for all input edge cases

**Testing:**
- Run on all 11 test prompts and verify each result
- Test with malformed input files (invalid JSON, missing files)
- Test with empty prompts, special characters

**Pitfalls:**
- String parameters with special characters (apostrophes in "Reverse the string 'hello'")
- The regex function has 3 params — make sure your comma logic works for any number
- The model might extract parameters incorrectly for complex prompts

---

### Day 6 — Polish, Quality, and Defense Prep (8 hours)

**Tasks:**
- Run `flake8 .` and fix all issues
- Run `mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs` and fix
- Add docstrings to all functions and classes
- Write the Makefile (install, run, debug, clean, lint)
- Write the README.md with all required sections
- Performance check: does it run within 5 minutes?
- Write tests if time permits

**Concepts to study:**
- Type hints for complex types (dict[str, Any], Optional, etc.)
- Flake8 common issues (line length, whitespace)
- How to explain constrained decoding clearly to a peer

**Deliverable:**
- Clean, lint-passing, type-checked codebase
- Complete README
- Working Makefile
- Ability to explain every part of the system

**Testing:**
- Full end-to-end run with `uv run python -m src`
- Lint passes with zero errors
- Have a friend ask you: "What happens at step N of generation?" — can you answer?

**Pitfalls:**
- mypy can be strict about numpy types — use `# type: ignore` sparingly and only when justified
- Don't forget the `--output` path defaults — make sure `data/output/` is created if it doesn't exist
- During peer eval they may change the input files — make sure nothing is hardcoded

---

### Day 7 (Buffer) — Hardening + Practice Defense

**Tasks:**
- Test with custom function definitions you write yourself
- Test with tricky prompts: "Add 3.14 and -2.5", "Reverse the string ''"
- Practice explaining the system to someone
- Practice live code modifications (they may ask you to change something during eval)
- Final review of all code

---

## Part 5: Implementation Strategy Summary

### How constrained decoding works (algorithm level):

1. **Determine the JSON template** from the function definitions. You know the output must be `{"name": "<fn_name>", "parameters": {<key-value pairs>}}`

2. **Decompose into segments**: fixed segments (literal text you force) and free segments (LLM-chosen content you constrain)

3. **Fixed segments**: `{"name": "` → force these tokens. No LLM needed.

4. **Function name (constrained free)**: Let the LLM generate token by token, but only allow tokens that are prefixes of valid function names. Once a name is uniquely determined, force the rest.

5. **Fixed segment**: `", "parameters": {` → force.

6. **For each parameter**: Force `"<key>": ` then constrain the value based on type.

7. **Close everything**: Force `}}`.

### How valid tokens are computed:

For each step, you ask: "Given what I've generated and where I am in the schema, which tokens could legally come next?"

- If you're in a fixed segment: only one token (or a small set) is valid
- If you're generating a function name: tokens whose text is a prefix of at least one remaining valid function name
- If you're generating a number value: tokens containing only `[0-9.\-]` characters  
- If you're generating a string value: most tokens are valid (anything except unescaped `"` unless you want to close the string)

### How parameters are extracted:

You don't "extract" parameters in the traditional sense. The model generates them within the constrained framework. The parameters appear directly in the generated JSON because your state machine ensures the correct keys appear in the correct order with the correct types.

---

## Part 6: Key Questions to Ask Yourself

These are the questions your peer evaluator is likely to ask. Make sure you can answer each one:

1. What happens if you DON'T do constrained decoding? (Try it — let the model free-generate and see the failure rate)
2. Walk me through what happens token by token for "Greet john"
3. Why can't you just use regex on the model's output instead?
4. What's the difference between syntactic constraints (valid JSON) and semantic constraints (correct schema)?
5. How do you handle the case where a token contains PART of a valid continuation? (e.g., token "fn_a" when both "fn_add_numbers" and "fn_another" are valid)
6. What would you need to change to support a new parameter type like "boolean"?
7. Could this approach work for nested JSON objects? What would be harder?

---

## Part 7: Resources

- **Tokenization**: HuggingFace tokenizer docs (conceptual understanding of BPE)
- **Constrained decoding**: The Outlines library's blog post on structured generation
- **JSON state machines**: RFC 8259 (the JSON spec) — it's short and defines exact grammar rules
- **Pydantic**: docs.pydantic.dev — focus on BaseModel, validators, and model_config
- **The Qwen3-0.6B model**: Note it uses SentencePiece-style tokenization
