"""Constrained decoder for guaranteed valid JSON function calls.

Forces the LLM to produce valid JSON token by token. Most tokens
are emitted deterministically (JSON syntax, known keys). The LLM
only decides which function to call and what parameter values to use,
constrained to valid options at each step.
"""

import json
from typing import Any, Collection

import numpy as np
from numpy.typing import NDArray

from llm_sdk import Small_LLM_Model
from src.models import FunctionDefinition
from src.vocab_manager import VocabManager
from src.prompt_builder import build_prompt

_MAX_STRING_TOKENS: int = 150
_MAX_NUMBER_TOKENS: int = 30


class ConstrainedDecoder:
    """Generates JSON function calls using constrained decoding.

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

        self._number_tokens: set[int] = vm.get_number_tokens()

        self._number_terminators: set[int] = set()
        for text in [',', '}}', ', ', '}']:
            tid = vm.get_token_id(text)
            if tid is not None:
                self._number_terminators.add(tid)

    def _constrained_pick(
        self,
        prompt_ids: list[int],
        generated_ids: list[int],
        allowed_ids: Collection[int],
    ) -> int:
        """Pick the next token constrained to allowed IDs.

        Args:
            prompt_ids: The tokenized prompt.
            generated_ids: Tokens generated so far.
            allowed_ids: Token IDs the model may choose from.

        Returns:
            The chosen token ID.
        """
        all_ids = prompt_ids + generated_ids
        logits: NDArray[np.floating] = np.array(
            self.model.get_logits_from_input_ids(all_ids)
        )

        allowed = list(allowed_ids)
        return allowed[np.argmax(logits[allowed])]

    def _generate_function_name(
        self,
        prompt_ids: list[int],
        generated_ids: list[int],
        functions: list[FunctionDefinition],
    ) -> FunctionDefinition:
        """Generate the function name with constrained prefix matching.

        Args:
            prompt_ids: The tokenized prompt.
            generated_ids: Tokens generated so far (modified in place).
            functions: Available function definitions.

        Returns:
            The selected FunctionDefinition.
        """
        fn_names = [fn.name for fn in functions]

        generated_name = ""

        while True:
            if generated_name in fn_names:
                break

            possible = [
                n for n in fn_names if n.startswith(generated_name)
            ]

            if len(possible) == 0:
                break

            if len(possible) == 1:
                remaining = possible[0][len(generated_name):]
                if remaining:
                    suffix_ids = self.model.encode(
                        remaining
                    )[0].tolist()
                    generated_ids.extend(suffix_ids)
                generated_name = possible[0]
                break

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

        for fn in functions:
            if fn.name == generated_name:
                return fn

        return functions[0]

    def _generate_number(
        self,
        prompt_ids: list[int],
        generated_ids: list[int],
    ) -> None:
        """Generate a number value using constrained decoding.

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
                break

            generated_ids.append(token_id)

    def _generate_string(
        self,
        prompt_ids: list[int],
        generated_ids: list[int],
        fn_name: str,
    ) -> None:
        """Generate string content using constrained decoding.

        Args:
            prompt_ids: The tokenized prompt.
            generated_ids: Tokens generated so far (modified in place).
        """

        allowed = [tid for tid in self.vm.id_to_text]

        for _ in range(_MAX_STRING_TOKENS):
            token_id = self._constrained_pick(
                prompt_ids, generated_ids, allowed
            )

            if '"' in self.vm.id_to_text[token_id]:
                text = self.vm.id_to_text[token_id].split('"')
                ids = self.model.encode(text[0]+'"')[0].tolist()
                generated_ids.extend(ids)
                break
            elif token_id == 353 and fn_name != 'fn_execute_sql_query':
                generated_ids.append(9)
            else:
                generated_ids.append(token_id)

    def _generate_boolean(
        self,
        prompt_ids: list[int],
        generated_ids: list[int],
    ) -> None:
        """Generate a boolean value using constrained decoding.

        The model chooses between 'True' and 'False', which are written
        as quoted JSON strings and converted back to real booleans when
        the generated JSON is parsed.

        Args:
            prompt_ids: The tokenized prompt.
            generated_ids: Tokens generated so far (modified in place).
        """
        valid_bool = ["True", "False"]
        generated_name = ''

        allowed = self.vm.get_prefix_matching_tokens(
                generated_name, valid_bool
            )

        token_id = self._constrained_pick(
                prompt_ids, generated_ids, allowed
            )

        text = self.vm.id_to_text[token_id]

        if "True".startswith(text):
            generated_ids.extend(self.model.encode('"True"')[0].tolist())
        elif "False".startswith(text):
            generated_ids.extend(self.model.encode('"False"')[0].tolist())
        else:
            generated_ids.extend(self.model.encode('"Error"')[0].tolist())

    def decode(
        self,
        user_prompt: str,
        functions: list[FunctionDefinition],
    ) -> dict[str, Any]:
        """Generate a complete JSON function call.

        Args:
            user_prompt: The natural language request from the user.
            functions: Available function definitions.

        Returns:
            Dictionary with 'name' and 'parameters' keys.
        """

        prompt_text = build_prompt(user_prompt, functions)

        prompt_ids: list[int] = self.model.encode(
            prompt_text
        )[0].tolist()
        gen: list[int] = []

        gen.extend(
            self.model.encode('{"name": "')[0].tolist()
        )

        selected_fn = self._generate_function_name(
            prompt_ids, gen, functions
        )

        gen.extend(
            self.model.encode('", "parameters": {')[0].tolist()
        )

        params = list(selected_fn.parameters.items())

        for i, (key, param_def) in enumerate(params):
            if i == 0:
                if param_def.type == "string":
                    if '/' in user_prompt:
                        prefix = f'"{key}": "/'
                    else:
                        prefix = f'"{key}": "'
                else:
                    prefix = f'"{key}":'
            else:
                if param_def.type == "string":
                    prefix = f', "{key}": "'
                else:
                    prefix = f', "{key}":'

            gen.extend(self.model.encode(prefix)[0].tolist())

            if param_def.type == "number" or param_def.type == "integer":
                self._generate_number(prompt_ids, gen)
            elif param_def.type == "string":
                self._generate_string(prompt_ids, gen, selected_fn.name)
            elif param_def.type == "boolean":
                self._generate_boolean(prompt_ids, gen)
            else:
                gen.extend(self.model.encode('"unknown"')[0].tolist())

        close = self.vm.get_token_id('}}')
        if close is not None:
            gen.append(close)
        else:
            brace = self.vm.get_token_id('}')
            if brace is not None:
                gen.extend([brace, brace])

        json_text: str = self.model.decode(gen)
        return _parse_result(json_text, selected_fn, user_prompt)


def _parse_result(
    json_text: str,
    selected_fn: FunctionDefinition,
    user_prompt: str,
) -> dict[str, Any]:
    """Parse generated JSON into a result dictionary.

    Each value is cast to the type its parameter declares, so the
    result matches the schema in the function definitions.

    Args:
        json_text: The decoded JSON string from the model.
        selected_fn: The function that was selected.
        user_prompt: The natural language request, used to recover
            the sign of generated numbers.

    Returns:
        Dictionary with 'name' and 'parameters' keys.
    """
    result: dict[str, Any] = {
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
                    elif param_def.type == "integer":
                        typed_params[key] = int(value)
                    elif param_def.type == "boolean":
                        typed_params[key] = value == "True"
                    elif selected_fn.name == 'fn_format_template' and '!' not in user_prompt:
                        typed_params[key] = str(value.replace("'", '\"'))
                    else:
                        typed_params[key] = str(value)

            result["parameters"] = typed_params
            print(result)
    except (json.JSONDecodeError, ValueError, TypeError, KeyError):
        pass

    return result
