"""First experiments with the LLM SDK."""
import sys
import json
import numpy as np

# This import works because llm_sdk/ is at the project root
# and uv run executes from the project root
from llm_sdk import Small_LLM_Model


def main() -> None:
    print("Loading model... (first run downloads ~1.2GB)")
    model = Small_LLM_Model()
    print("Model loaded!\n")

    # === Experiment 1: Basic encode/decode ===
    print("=== Experiment 1: encode / decode ===")
    for text in ["hello", "Hello", "fn_add_numbers", '{"name"']:
        ids = model.encode(text)[0].tolist()
        decoded = model.decode(ids)
        print(f"  {text!r:30} → IDs: {ids} → decoded: {decoded!r}")

    # === Experiment 2: Explore the vocabulary ===
    print("\n=== Experiment 2: vocabulary ===")
    vocab_path = model.get_path_to_vocab_file()
    print(f"  Vocab file: {vocab_path}")
    with open(vocab_path, encoding="utf-8") as f:
        vocab = json.load(f)
    print(f"  Vocabulary size: {len(vocab)}")

    # Invert: id → text
    id_to_text = {v: k for k, v in vocab.items()}

    # Show some sample entries
    print("  Sample entries:")
    for tid in [0, 1, 2, 50, 100, 500, 1000]:
        print(f"    Token {tid}: {id_to_text.get(tid)!r}")

    # === Experiment 3: Find interesting tokens ===
    print("\n=== Experiment 3: token hunting ===")

    # Tokens that are purely digits
    digit_tokens = {tid: txt for tid, txt in id_to_text.items()
                    if txt and all(c in '0123456789' for c in txt)}
    print(f"  Pure digit tokens: {len(digit_tokens)}")
    for tid, txt in list(digit_tokens.items()):
        print(f"    {tid}: {txt!r}")

    # Tokens containing "fn"
    fn_tokens = {tid: txt for tid, txt in id_to_text.items()
                 if "fn" in txt.lower()}
    print(f"  Tokens with 'fn': {len(fn_tokens)}")
    for tid, txt in list(fn_tokens.items())[:8]:
        print(f"    {tid}: {txt!r}")

    # Tokens that start with {
    brace_tokens = {tid: txt for tid, txt in id_to_text.items()
                    if txt.startswith("{")}
    print(f"  Tokens starting with '{{': {len(brace_tokens)}")
    for tid, txt in list(brace_tokens.items())[:8]:
        print(f"    {tid}: {txt!r}")

    # === Experiment 4: Free generation (no constraints) ===
    print("\n=== Experiment 4: free generation ===")
    prompt = 'What is the sum of 2 and 3? Respond with JSON only:'
    input_ids = model.encode(prompt)[0].tolist()
    print(f"  Prompt tokens: {len(input_ids)}")

    generated: list[int] = []
    print("  Generated: ", end="")
    counter = 0
    for _ in range(62):
        logits = model.get_logits_from_input_ids(input_ids + generated)
        next_id = int(np.argmax(logits))
        generated.append(next_id)
        print(model.decode([next_id]), end="", flush=True)
    print("\n")


    # === Experiment 5: First constrained step! ===
    print("=== Experiment 5: first constrained decode ===")
    prompt = "What is the sum of 2 and 3?"
    input_ids = model.encode(prompt)[0].tolist()
    logits = np.array(
        model.get_logits_from_input_ids(input_ids)
    )

    # What does the model WANT to say? (unconstrained)
    unconstrained_id = int(np.argmax(logits))
    print(f"  Model wants to say: {id_to_text.get(unconstrained_id)!r}"
          f" (token {unconstrained_id}, logit {logits[unconstrained_id]:.2f})")

    # Force it to start JSON: only allow tokens starting with "{"
    valid_ids = [tid for tid, txt in id_to_text.items()
                 if txt.startswith("{")]
    masked = np.full_like(logits, -np.inf)
    for tid in valid_ids:
        masked[tid] = logits[tid]
    constrained_id = int(np.argmax(masked))
    print(f"  After constraining: {id_to_text.get(constrained_id)!r}"
          f" (token {constrained_id}, logit {logits[constrained_id]:.2f})")
    print(f"  → You just forced the model to start with JSON!")

    print("\n\n\n")

    print("=== Deeper investigation ===\n")

    # 1. What are the individual tokens of fn_add_numbers?
    print("=== Function name token breakdown ===")
    for tid in [8822, 2891, 32964]:
        print(f"  {tid}: {model.decode([tid])!r}")

    # 2. What about ALL function names?
    print("\n=== All function name tokenizations ===")
    fn_names = ["fn_add_numbers", "fn_greet", "fn_reverse_string",
                "fn_get_square_root", "fn_substitute_string_with_regex"]
    for name in fn_names:
        ids = model.encode(name)[0].tolist()
        tokens = [model.decode([tid]) for tid in ids]
        print(f"  {name}")
        print(f"    IDs: {ids}")
        print(f"    Tokens: {tokens}")

    # 3. How does '{"name": "' tokenize?
    print("\n=== JSON prefix tokenization ===")
    for s in ['{"name": "', '", "parameters": {', '}}']:
        ids = model.encode(s)[0].tolist()
        tokens = [model.decode([tid]) for tid in ids]
        print(f"  {s!r}")
        print(f"    IDs: {ids}")
        print(f"    Tokens: {tokens}")

    # 4. Understand the special characters in vocab
    print("\n=== Special character mapping ===")
    test_chars = {"Ġ": None, "Ċ": None, "č": None}
    for char in test_chars:
        # Find a token that's JUST this special char
        matches = [tid for tid, txt in id_to_text.items() if txt == char]
        if matches:
            decoded = model.decode(matches[0:1])
            print(f"  '{char}' (token {matches[0]}) decodes to: {decoded!r}")

    # 5. Verify: encode then decode each token individually
    print("\n=== Token-by-token decode of '{\"name\": \"' ===")
    ids = model.encode('{"name": "')[0].tolist()
    running = ""
    for tid in ids:
        piece = model.decode([tid])
        running += piece
        print(f"  +{piece!r:15} → running: {running!r}")


if __name__ == "__main__":
    main()
