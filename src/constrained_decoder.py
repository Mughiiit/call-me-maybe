"""Constrained decoder for guaranteed valid JSON function calls.

Forces the LLM to produce valid JSON token by token. Most tokens
are emitted deterministically (JSON syntax, known keys). The LLM
only decides which function to call and what parameter values to use,
constrained to valid options at each step.
"""

import json

import numpy as np
from numpy.typing import NDArray

from llm_sdk import Small_LLM_Model
from src.models import FunctionDefinition
from src.vocab_manager import VocabManager

_MAX_STRING_TOKENS: int = 150
_MAX_NUMBER_TOKENS: int = 30


class ConstrainedDecoder:
    """Generates JSON function calls using constrained decoding.

    Precomputes token sets at init time so they are reused across
    multiple prompts. The LLM is only consulted for function name
    selection and parameter value generation — all JSON structure
    is forced deterministically.

    Attributes:
        model: The loaded LLM instance.
        vm: Vocabulary manager for token lookups.
    """

    def __init__(
        self, model: Small_LLM_Model, vm: VocabManager
    ) -> None:
        """Initialize the decoder and precompute token sets.

        Args:
            model: The loaded LLM for inference.
            vm: Vocabulary manager with token lookups.
        """
        self.model = model
        self.vm = vm

        # Precompute token sets used during generation
        self._number_tokens: set[int] = vm.get_number_tokens()
        self._safe_string_tokens: set[int] = self._build_safe_string_tokens()

        # Closing quote for string values
        self._quote_id: int | None = vm.get_token_id('"')

        # Terminators that signal end of a number value
        self._number_terminators: set[int] = set()
        for text in [',', '}}', ', ', '}']:
            tid = vm.get_token_id(text)
            if tid is not None:
                self._number_terminators.add(tid)

    def _build_safe_string_tokens(self) -> set[int]:
        """Build the set of tokens valid inside a JSON string.

        Excludes tokens containing unescaped double quotes,
        newlines, or carriage returns.

        Returns:
            Set of token IDs safe for string content.
        """
        safe: set[int] = set()
        for tid, text in self.vm.id_to_text.items():
            if '"' not in text and '\n' not in text and '\r' not in text:
                safe.add(tid)
        return safe

    def _constrained_pick(
        self,
        prompt_ids: list[int],
        generated_ids: list[int],
        allowed_ids: set[int],
    ) -> int:
        """Pick the next token constrained to allowed IDs.

        Gets logits from the model, masks everything except allowed
        tokens to -infinity, then picks the highest scoring one.

        Args:
            prompt_ids: The tokenized prompt.
            generated_ids: Tokens generated so far.
            allowed_ids: Set of token IDs the model may choose from.

        Returns:
            The chosen token ID.
        """
        all_ids = prompt_ids + generated_ids
        logits: NDArray[np.floating] = np.array(
            self.model.get_logits_from_input_ids(all_ids)
        )

        mask: NDArray[np.floating] = np.full(
            self.vm.vocab_size, -np.inf, dtype=logits.dtype
        )
        for tid in allowed_ids:
            if tid < len(logits):
                mask[tid] = logits[tid]

        return int(np.argmax(mask))

    def _generate_function_name(
        self,
        prompt_ids: list[int],
        generated_ids: list[int],
        functions: list[FunctionDefinition],
    ) -> FunctionDefinition:
        """Generate the function name with constrained prefix matching.

        Forces the 'fn' prefix, then lets the LLM choose from tokens
        that are valid prefixes of known function names. Once only one
        function remains possible, forces the rest deterministically.

        Args:
            prompt_ids: The tokenized prompt.
            generated_ids: Tokens generated so far (modified in place).
            functions: Available function definitions.

        Returns:
            The selected FunctionDefinition.
        """
        fn_names = [fn.name for fn in functions]

        # Force the "fn" prefix — all function names start with it
        fn_token = self.vm.get_token_id('fn')
        if fn_token is not None:
            generated_ids.append(fn_token)

        generated_name = "fn"

        while True:
            # Check if name exactly matches a function
            if generated_name in fn_names:
                break

            # Check how many functions are still possible
            possible = [
                n for n in fn_names if n.startswith(generated_name)
            ]

            if len(possible) == 0:
                # No match — shouldn't happen with valid input
                break

            if len(possible) == 1:
                # Only one option — force the remaining suffix
                remaining = possible[0][len(generated_name):]
                if remaining:
                    suffix_ids = self.model.encode(
                        remaining
                    )[0].tolist()
                    generated_ids.extend(suffix_ids)
                generated_name = possible[0]
                break

            # Multiple possibilities — let the LLM decide
            allowed = self.vm.get_prefix_matching_tokens(
                generated_name, fn_names
            )
            if not allowed:
                break

            token_id = self._constrained_pick(
                prompt_ids, generated_ids, allowed
            )
            generated_ids.append(token_id)
            generated_name += self.vm.get_token_text(token_id)

        # Return the matching function definition
        for fn in functions:
            if fn.name == generated_name:
                return fn

        # Fallback: return first function
        return functions[0]

    def _generate_number(
        self,
        prompt_ids: list[int],
        generated_ids: list[int],
    ) -> None:
        """Generate a number value using constrained decoding.

        Allows digits, decimal points, and minus signs. Stops when
        the model prefers a terminator token (comma or closing brace)
        over any number token.

        Args:
            prompt_ids: The tokenized prompt.
            generated_ids: Tokens generated so far (modified in place).
        """
        allowed = self._number_tokens | self._number_terminators

        for _ in range(_MAX_NUMBER_TOKENS):
            token_id = self._constrained_pick(
                prompt_ids, generated_ids, allowed
            )

            if token_id in self._number_terminators:
                # Number is done — don't append the terminator
                break

            generated_ids.append(token_id)

    def _generate_string(
        self,
        prompt_ids: list[int],
        generated_ids: list[int],
    ) -> None:
        """Generate string content using constrained decoding.

        Allows any token that doesn't contain an unescaped quote.
        Stops when the model picks the closing quote token, which
        is appended to the generated sequence.

        Args:
            prompt_ids: The tokenized prompt.
            generated_ids: Tokens generated so far (modified in place).
        """
        terminators: set[int] = set()
        if self._quote_id is not None:
            terminators.add(self._quote_id)

        allowed = self._safe_string_tokens | terminators

        for _ in range(_MAX_STRING_TOKENS):
            token_id = self._constrained_pick(
                prompt_ids, generated_ids, allowed
            )

            if token_id in terminators:
                # Append closing quote and stop
                generated_ids.append(token_id)
                break
            else:
                generated_ids.append(token_id)

    def decode(
        self,
        prompt_text: str,
        functions: list[FunctionDefinition],
    ) -> dict[str, object]:
        """Generate a complete JSON function call.

        This is the main entry point. Forces JSON structure tokens
        deterministically and uses the LLM (with constrained choices)
        only for the function name and parameter values.

        Generation pattern:
            {"name": "fn<LLM>...", "parameters": {<key-value pairs>}}

        Args:
            prompt_text: The formatted prompt with function descriptions.
            functions: Available function definitions.

        Returns:
            Dictionary with 'name' and 'parameters' keys.
        """
        prompt_ids: list[int] = self.model.encode(
            prompt_text
        )[0].tolist()
        gen: list[int] = []

        # === Force: {"name": " ===
        gen.extend(
            self.model.encode('{"name": "')[0].tolist()
        )

        # === LLM decides: function name ===
        selected_fn = self._generate_function_name(
            prompt_ids, gen, functions
        )

        # === Force: ", "parameters": { ===
        gen.extend(
            self.model.encode('", "parameters": {')[0].tolist()
        )

        # === Generate parameter key-value pairs ===
        params = list(selected_fn.parameters.items())

        for i, (key, param_def) in enumerate(params):
            # Build the key prefix string
            if i == 0:
                if param_def.type == "string":
                    prefix = f'"{key}": "'
                else:
                    prefix = f'"{key}": '
            else:
                if param_def.type == "string":
                    prefix = f', "{key}": "'
                else:
                    prefix = f', "{key}": '

            # Force key prefix tokens
            gen.extend(self.model.encode(prefix)[0].tolist())

            # Generate the value
            if param_def.type == "number":
                self._generate_number(prompt_ids, gen)
            else:
                self._generate_string(prompt_ids, gen)

        # === Force: }} ===
        close = self.vm.get_token_id('}}')
        if close is not None:
            gen.append(close)
        else:
            brace = self.vm.get_token_id('}')
            if brace is not None:
                gen.extend([brace, brace])

        # Decode and parse the result
        json_text: str = self.model.decode(gen)
        return _parse_result(json_text, selected_fn)


def _parse_result(
    json_text: str,
    selected_fn: FunctionDefinition,
) -> dict[str, object]:
    """Parse generated JSON into a result dictionary.

    Uses json.loads to extract parameter values, then casts
    them to the types declared in the function definition.

    Args:
        json_text: The decoded JSON string from the model.
        selected_fn: The function that was selected.

    Returns:
        Dictionary with 'name' and 'parameters' keys.
    """
    result: dict[str, object] = {
        "name": selected_fn.name,
        "parameters": {},
    }

    try:
        parsed = json.loads(json_text)
        if isinstance(parsed, dict) and "parameters" in parsed:
            raw_params = parsed["parameters"]
            typed_params: dict[str, object] = {}

            for key, param_def in selected_fn.parameters.items():
                if key in raw_params:
                    value = raw_params[key]
                    if param_def.type == "number":
                        typed_params[key] = float(value)
                    else:
                        typed_params[key] = str(value)

            result["parameters"] = typed_params
    except (json.JSONDecodeError, ValueError, TypeError, KeyError):
        pass

    return result
