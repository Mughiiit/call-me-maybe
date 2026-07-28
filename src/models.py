from typing import Any
from pydantic import BaseModel


class ParameterDefinition(BaseModel):
    """Schema for a single function parameter."""

    type: str


class FunctionDefinition(BaseModel):
    """Schema for a function that can be called."""

    name: str
    description: str
    parameters: dict[str, ParameterDefinition]
    returns: ParameterDefinition


class PromptEntry(BaseModel):
    """A single test prompt from the input file."""

    prompt: str


class FunctionCallResult(BaseModel):
    """The output for a single prompt"""

    prompt: str
    name: str
    parameters: dict[str, Any]
