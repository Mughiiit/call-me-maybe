"""Entry point for the Call Me Maybe constrained decoding system.

Translates natural language prompts into structured JSON function
calls using a small LLM with constrained decoding.

Usage:
    uv run python -m src [options]

Options:
    --functions_definition PATH  Path to function definitions JSON
    --input PATH                 Path to input prompts JSON
    --output PATH                Path to write results JSON
"""

import argparse
import sys
import time
from typing import Any

try:
    from llm_sdk import Small_LLM_Model
except ImportError as import_error:
    print(f"Error: Could not import llm_sdk: {import_error}")
    print("Run 'uv sync' to install the project dependencies.")
    sys.exit(1)
from src.constrained_decoder import ConstrainedDecoder
from src.io_handler import load_json, save_json
from src.models import (
    FunctionCallResult,
    FunctionDefinition,
    PromptEntry,
)
from src.vocab_manager import VocabManager

_DEFAULT_FUNCTIONS = "data/input/functions_definition.json"
_DEFAULT_INPUT = "data/input/function_calling_tests.json"
_DEFAULT_OUTPUT = "data/output/function_calling_results.json"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments with file paths.
    """
    parser = argparse.ArgumentParser(
        description="Constrained decoding for function calling"
    )
    parser.add_argument(
        "--functions_definition",
        default=_DEFAULT_FUNCTIONS,
        help="Path to function definitions JSON",
    )
    parser.add_argument(
        "--input",
        default=_DEFAULT_INPUT,
        help="Path to input prompts JSON",
    )
    parser.add_argument(
        "--output",
        default=_DEFAULT_OUTPUT,
        help="Path to write results JSON",
    )
    return parser.parse_args()


def main() -> None:
    """Run the constrained decoding pipeline."""
    args = parse_args()

    raw_functions = load_json(args.functions_definition)
    raw_prompts = load_json(args.input)

    try:
        functions = [FunctionDefinition(**f) for f in raw_functions]
    except Exception as e:
        print(f"Error: Invalid function definitions: {e}")
        sys.exit(1)

    fn_unknown: dict[str, Any] = {
        "name": "fn_unknown",
        "description": "Fallback for requests that cannot be resolved: "
        "an empty or unclear request, "
        "or one that matches no other function or lacks a required value.",
        "parameters": {},
        "returns": {
            "type": "string"
            }
        }

    functions.insert(0, FunctionDefinition(**fn_unknown))

    try:
        prompts = [PromptEntry(**p) for p in raw_prompts]
    except Exception as e:
        print(f"Error: Invalid prompt entries: {e}")
        sys.exit(1)

    print("\nLoading model...\n")
    try:
        model = Small_LLM_Model()
        print("\nModel loaded.")

        vocab_path = model.get_path_to_vocab_file()
        vm = VocabManager(vocab_path)
    except Exception as e:
        print(f"Error: Could not load the model or its vocabulary: {e}")
        print("Check the network connection and the space left in HF_HOME.")
        sys.exit(1)

    decoder = ConstrainedDecoder(model, vm)

    results: list[dict[str, Any]] = []

    for i, entry in enumerate(prompts):
        print(f"\n~ Processing [{i + 1}/{len(prompts)}]: {entry.prompt}")

        try:
            raw_result = decoder.decode(entry.prompt, functions)
            result = FunctionCallResult(
                prompt=entry.prompt,
                name=str(raw_result["name"]),
                parameters=raw_result.get("parameters", {}),
            )
            results.append(result.model_dump())
            print(f"  → {result.name}")
        except Exception as e:
            print(f"  Error: {e}")
            fallback = FunctionCallResult(
                prompt=entry.prompt,
                name="error",
                parameters={},
            )
            results.append(fallback.model_dump())

    save_json(results, args.output)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    try:
        start_time = time.perf_counter()
        main()
        end_time = time.perf_counter()
        execution_time = end_time - start_time
        print(f"Process finished in {execution_time/60:.4f} minutes")
    except KeyboardInterrupt:
        print("keyboard interupt detected")
        sys.exit(0)
