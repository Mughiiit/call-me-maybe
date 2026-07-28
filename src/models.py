"""Pydantic schemas for the function calling pipeline.

Every JSON document the program reads or writes passes through one of
these models, so a malformed input file is rejected with a clear
validation error instead of failing somewhere deeper in the decoder.
"""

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
    """One entry of the output file: the call chosen for a prompt."""

    prompt: str
    name: str
    parameters: dict[str, Any]
