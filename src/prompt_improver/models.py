"""Core data models for prompt-improver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Severity = Literal["error", "warning", "info"]
SourceFormat = Literal["raw", "yaml"]
CompileTarget = Literal["xml", "markdown", "yaml"]
AuditFormat = Literal["table", "json", "markdown"]


@dataclass(frozen=True)
class Finding:
    """A single line-referenced structural finding produced by the analyzer."""

    axis: str
    code: str
    severity: Severity
    message: str
    line: int = 1
    end_line: int | None = None
    suggestion: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "axis": self.axis,
            "code": self.code,
            "severity": self.severity,
            "line": self.line,
            "message": self.message,
        }
        if self.end_line is not None and self.end_line != self.line:
            payload["end_line"] = self.end_line
        if self.suggestion:
            payload["suggestion"] = self.suggestion
        return payload


@dataclass(frozen=True)
class AxisScore:
    """Score breakdown for one of the 8 prompt engineering axes."""

    axis: str
    label: str
    score: int
    max_score: int
    summary: str
    findings_count: int = 0

    @property
    def ratio(self) -> float:
        return (self.score / self.max_score) if self.max_score > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "label": self.label,
            "score": self.score,
            "max_score": self.max_score,
            "findings_count": self.findings_count,
            "summary": self.summary,
        }


@dataclass
class VariableSpec:
    """Schema specification for a prompt template variable."""

    name: str
    var_type: str = "string"
    required: bool = True
    description: str = ""
    default: Any = None
    untrusted: bool = False
    enum: list[Any] = field(default_factory=list)
    pattern: str | None = None
    line: int = 1

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "type": self.var_type,
            "required": self.required,
            "untrusted": self.untrusted,
        }
        if self.description:
            data["description"] = self.description
        if self.default is not None:
            data["default"] = self.default
        if self.enum:
            data["enum"] = list(self.enum)
        if self.pattern:
            data["pattern"] = self.pattern
        return data


@dataclass
class OutputContract:
    """Explicit output format and schema specification."""

    format: str = ""
    description: str = ""
    schema: dict[str, Any] = field(default_factory=dict)
    rules: list[str] = field(default_factory=list)
    example: str = ""
    line: int | None = None

    @property
    def is_defined(self) -> bool:
        return bool(
            self.format.strip()
            or self.description.strip()
            or self.schema
            or self.rules
            or self.example.strip()
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        if self.format:
            data["format"] = self.format
        if self.description:
            data["description"] = self.description
        if self.schema:
            data["schema"] = self.schema
        if self.rules:
            data["rules"] = list(self.rules)
        if self.example:
            data["example"] = self.example
        return data


@dataclass
class PromptSpec:
    """Normalized representation of a prompt from raw text or a YAML spec."""

    name: str = "untitled-prompt"
    version: str = "1.0.0"
    description: str = ""
    role: str = ""
    task: str = ""
    context: str = ""
    instructions: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    variables: dict[str, VariableSpec] = field(default_factory=dict)
    output_contract: OutputContract = field(default_factory=OutputContract)
    examples: list[dict[str, str]] = field(default_factory=list)
    injection_policy: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    source_format: SourceFormat = "raw"
    source_path: str | None = None
    line_map: dict[str, int] = field(default_factory=dict)
    spec_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "role": self.role,
            "task": self.task,
            "context": self.context,
            "instructions": list(self.instructions),
            "constraints": list(self.constraints),
            "variables": {k: v.to_dict() for k, v in self.variables.items()},
            "output_contract": self.output_contract.to_dict(),
            "examples": [dict(ex) for ex in self.examples],
            "injection_policy": self.injection_policy,
            "metadata": dict(self.metadata),
            "source_format": self.source_format,
            "spec_hash": self.spec_hash,
        }


@dataclass
class AuditReport:
    """Complete deterministic audit report and prompt card."""

    spec_name: str
    spec_version: str
    source_format: SourceFormat
    source_path: str | None
    spec_hash: str
    score: int
    grade: str
    axes: list[AxisScore]
    findings: list[Finding]
    metrics: dict[str, Any]

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    @property
    def info_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "info")

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_card": {
                "name": self.spec_name,
                "version": self.spec_version,
                "source_format": self.source_format,
                "source_path": self.source_path,
                "spec_hash": self.spec_hash,
                "score": self.score,
                "grade": self.grade,
                "summary": {
                    "errors": self.error_count,
                    "warnings": self.warning_count,
                    "info": self.info_count,
                    "total_findings": len(self.findings),
                },
                "metrics": self.metrics,
            },
            "axes": [a.to_dict() for a in self.axes],
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass
class RenderResult:
    """Result of validating a payload and rendering a prompt template."""

    rendered: str
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    used_variables: list[str] = field(default_factory=list)
    missing_variables: list[str] = field(default_factory=list)
    unused_payload_keys: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "used_variables": list(self.used_variables),
            "missing_variables": list(self.missing_variables),
            "unused_payload_keys": list(self.unused_payload_keys),
            "rendered": self.rendered,
        }
