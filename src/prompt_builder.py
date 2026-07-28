"""Prompt builder for constrained decoding.

Constructs a chat-formatted prompt that lets the LLM pick one function
and extract its parameter values from a natural language request.

The prompt uses the Qwen chat template because the SDK model is
instruct-tuned: the same rules written as a plain completion prompt
score markedly worse at picking the fallback function. Thinking is
disabled with an empty '<think>' block so the assistant turn starts
directly on the JSON call.

The decoder appends '{"name": "' right after this text, so the prompt
ends exactly where the JSON begins.
"""

from src.models import FunctionDefinition

_UNKNOWN_FUNCTION = "fn_unknown"


def _format_signature(fn: FunctionDefinition) -> str:
    """Render a function as a typed one-line signature.

    Args:
        fn: The function definition to render.

    Returns:
        A signature such as 'fn_add(a: number, b: number) -> number'.
    """
    params = ", ".join(
        f"{name}: {param.type}" for name, param in fn.parameters.items()
    )
    return f"{fn.name}({params}) -> {fn.returns.type}"


def build_prompt(
    user_query: str,
    functions: list[FunctionDefinition],
) -> str:
    """Build a prompt for the LLM to guide function selection.

    Args:
        user_query: The natural language request from the user.
        functions: Available function definitions to choose from.

    Returns:
        A formatted prompt string ready for tokenization.
    """
    signatures = "\n".join(
        f"- {_format_signature(fn)}: {fn.description}" for fn in functions
    )

    return (
        "<|im_start|>system\n"
        f"Functions:\n{signatures}\n"
        "Reply with one JSON call.\n"
        "1. Pick the function whose description does exactly what is "
        "asked.\n"
        f"2. Call {_UNKNOWN_FUNCTION} if none does, or if the request does "
        "not supply every argument that function needs.\n"
        "3. Write regexes with character classes such as [0-9], never "
        "backslash escapes.<|im_end|>\n"
        f"<|im_start|>user\n{user_query}<|im_end|>\n"
        # Empty think block: the decoder appends '{"name": "' after this
        # text, so the JSON call starts here.
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
