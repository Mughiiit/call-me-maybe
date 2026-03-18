"""Prompt builder for constrained decoding.

Constructs prompts that give the LLM enough context to select
the correct function and extract parameter values from natural
language queries.
"""

from src.models import FunctionDefinition


def build_prompt(
    user_query: str,
    functions: list[FunctionDefinition],
) -> str:
    """Build a prompt for the LLM to guide function selection.

    The prompt lists available functions with their descriptions
    and parameter signatures, then presents the user query. This
    gives the model enough context to pick the right function and
    extract parameter values during constrained decoding.

    Args:
        user_query: The natural language question from the user.
        functions: Available function definitions to choose from.

    Returns:
        A formatted prompt string ready for tokenization.
    """
    lines: list[str] = []
    lines.append("You are a function calling assistant.")
    lines.append("Available functions:")
    lines.append("")

    for fn in functions:
        params = ", ".join(
            f"{name}: {param.type}"
            for name, param in fn.parameters.items()
        )
        lines.append(f"- {fn.name}({params}): {fn.description}")

    lines.append("")
    lines.append(f"User query: {user_query}")
    lines.append("")
    lines.append(
        "Respond with a JSON object containing the function name "
        "and parameters."
    )

    return "\n".join(lines)
