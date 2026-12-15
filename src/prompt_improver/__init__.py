"""prompt-improver: deterministic structural linter and template compiler for prompts."""

from __future__ import annotations

from prompt_improver.analyzer import AXIS_WEIGHTS, analyze_prompt, analyze_spec
from prompt_improver.compiler import compile_prompt
from prompt_improver.models import (
    AuditReport,
    AxisScore,
    Finding,
    OutputContract,
    PromptSpec,
    RenderResult,
    VariableSpec,
)
from prompt_improver.renderer import render_prompt
from prompt_improver.reporter import format_audit_report
from prompt_improver.spec import load_spec, load_spec_from_text
from prompt_improver.yaml_parser import YAMLParseError, dumps_yaml, loads_yaml

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AXIS_WEIGHTS",
    "AuditReport",
    "AxisScore",
    "Finding",
    "OutputContract",
    "PromptSpec",
    "RenderResult",
    "VariableSpec",
    "YAMLParseError",
    "analyze_prompt",
    "analyze_spec",
    "compile_prompt",
    "dumps_yaml",
    "format_audit_report",
    "load_spec",
    "load_spec_from_text",
    "loads_yaml",
    "render_prompt",
]
