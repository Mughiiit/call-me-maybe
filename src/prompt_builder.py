"""Prompt builder for constrained decoding.

Constructs a short completion-style prompt that lets the LLM pick one
function and extract its parameter values from a natural language
request.

The decoder appends '{"name": "' right after this text, so the prompt
ends just before the JSON call, on a fresh line.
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
        user_query: The natural language request from the user. May be
            empty, in which case the model is expected to answer with
            the fallback function.
        functions: Available function definitions to choose from.

    Returns:
        A formatted prompt string ready for tokenization.
    """
    lines: list[str] = [
        "Role: you are a perfect function calling assistant"
        " that prioritizes accuracy"
        "Instruction: from the allowed functions definitions "
        "choose the correct function name that PERFECTLY "
        "matches the user request. If no function definition matches the "
        "request semantic intent (e.g. if the user asks for addition but "
        "no function that handles addition is listed, """
        "you MUST choose 'fn_unknown'). "
        "Provide the necessary"
        " Answer in JSON format"
        "Allowed Functions Definitions:",
    ]

    for fn in functions:
        lines.append(f"- {_format_signature(fn)}: {fn.description}")

    lines.extend([
        f"User request: {user_query}",
        # Trailing empty line: the decoder appends '{"name": "' after
        # this text, so the JSON must start on a fresh line.
        "",
    ])

    return "\n".join(lines)
