"""Test the vocabulary manager."""

from llm_sdk import Small_LLM_Model
from src.vocab_manager import VocabManager


def main() -> None:
    print("Loading model to get vocab path...")
    model = Small_LLM_Model()
    vocab_path = model.get_path_to_vocab_file()

    print("Building VocabManager...")
    vm = VocabManager(vocab_path)
    print(f"  Vocabulary size: {vm.vocab_size}")

    # === Test 1: Exact lookup ===
    print("\n=== Test 1: Exact token lookup ===")
    for text in ['{"', 'name', '":', ' "', 'fn', '}}', ',']:
        tid = vm.get_token_id(text)
        print(f"  {text!r:15} → token ID: {tid}")

    # === Test 2: Verify special character decoding ===
    print("\n=== Test 2: Special characters ===")
    # Token 220 should be space (was Ġ in raw vocab)
    print(f"  Token 220 text: {vm.get_token_text(220)!r}")
    # Token 198 should be newline (was Ċ in raw vocab)
    print(f"  Token 198 text: {vm.get_token_text(198)!r}")

    # === Test 3: Digit tokens ===
    print("\n=== Test 3: Digit tokens ===")
    digits = vm.get_digit_tokens()
    print(f"  Count: {len(digits)}")
    for tid in sorted(digits):
        print(f"  Token {tid}: {vm.get_token_text(tid)!r}")

    # === Test 4: Number tokens ===
    print("\n=== Test 4: Number tokens ===")
    numbers = vm.get_number_tokens()
    print(f"  Count: {len(numbers)}")
    for tid in sorted(list(numbers))[:15]:
        print(f"  Token {tid}: {vm.get_token_text(tid)!r}")

    # === Test 5: Prefix matching for function names ===
    print("\n=== Test 5: Prefix matching ===")
    fn_names = [
        "fn_add_numbers",
        "fn_greet",
        "fn_reverse_string",
        "fn_get_square_root",
        "fn_substitute_string_with_regex",
    ]

    # After generating "fn", what tokens are valid?
    matches = vm.get_prefix_matching_tokens("fn", fn_names)
    print(f"  After 'fn', valid tokens ({len(matches)}):")
    for tid in sorted(matches):
        print(f"    {tid}: {vm.get_token_text(tid)!r}")

    # After generating "fn_add", what tokens are valid?
    matches = vm.get_prefix_matching_tokens("fn_add", fn_names)
    print(f"\n  After 'fn_add', valid tokens ({len(matches)}):")
    for tid in sorted(matches):
        print(f"    {tid}: {vm.get_token_text(tid)!r}")

    # After generating "fn_g", what tokens are valid?
    matches = vm.get_prefix_matching_tokens("fn_g", fn_names)
    print(f"\n  After 'fn_g', valid tokens ({len(matches)}):")
    for tid in sorted(matches):
        print(f"    {tid}: {vm.get_token_text(tid)!r}")

    # === Test 6: Verify encode → vocab consistency ===
    print("\n=== Test 6: Encode vs vocab consistency ===")
    ids = model.encode("fn_add_numbers")[0].tolist()
    print(f"  encode('fn_add_numbers') → {ids}")
    for tid in ids:
        model_text = model.decode([tid])
        vocab_text = vm.get_token_text(tid)
        match = "OK" if model_text == vocab_text else "MISMATCH!"
        print(f"    Token {tid}: model={model_text!r} "
              f"vocab={vocab_text!r} {match}")

    print("\nDone!")


if __name__ == "__main__":
    main()
