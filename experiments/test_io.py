"""Test the IO handler functions."""

import json
import os
from src.io_handler import load_json, save_json


def main() -> None:
    # === Test 1: Load valid JSON ===
    print("=== Test 1: Load valid files ===")
    prompts = load_json("data/input/function_calling_tests.json")
    print(f"  Loaded {len(prompts)} prompts")
    print(f"  First: {prompts[0]}")

    functions = load_json("data/input/functions_definition.json")
    print(f"  Loaded {len(functions)} functions")
    print(f"  First: {functions[0]['name']}")

    # === Test 2: Load non-existent file ===
    print("\n=== Test 2: Non-existent file ===")
    print("  (This should print an error and exit.)")
    print("  Skipping to keep tests running. Uncomment to try:")
    print("  # load_json('data/input/does_not_exist.json')")

    # === Test 3: Save output ===
    print("\n=== Test 3: Save JSON ===")
    test_output = [
        {
            "prompt": "What is the sum of 2 and 3?",
            "name": "fn_add_numbers",
            "parameters": {"a": 2.0, "b": 3.0}
        }
    ]
    output_path = "data/output/test_output.json"
    save_json(test_output, output_path)
    print(f"  Saved to {output_path}")

    # Verify it was written correctly
    with open(output_path, encoding="utf-8") as f:
        loaded_back = json.load(f)
    print(f"  Loaded back: {loaded_back}")
    assert loaded_back == test_output, "Mismatch!"
    print("  Round-trip OK!")

    # Clean up
    os.remove(output_path)
    print("  Cleaned up test file")

    # === Test 4: Save to nested directory that doesn't exist ===
    print("\n=== Test 4: Save to new directory ===")
    nested_path = "data/output/nested/deep/test.json"
    save_json(test_output, nested_path)
    print(f"  Saved to {nested_path}")
    assert os.path.exists(nested_path), "File not created!"
    print("  Directory creation OK!")

    # Clean up
    os.remove(nested_path)
    os.removedirs("data/output/nested/deep")
    print("  Cleaned up")

    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
