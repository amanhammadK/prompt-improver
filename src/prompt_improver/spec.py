"""Prompt specification loading, extraction, variable parsing, and hashing."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from prompt_improver.models import OutputContract, PromptSpec, VariableSpec
from prompt_improver.yaml_parser import YAMLParseError, loads_yaml_with_lines

# Placeholder syntax patterns.
MUSTACHE_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_.-]*)\s*\}\}")
DOLLAR_BRACE_VAR_RE = re.compile(r"\$\{\s*([a-zA-Z_][a-zA-Z0-9_.-]*)\s*\}")
SINGLE_BRACE_VAR_RE = re.compile(r"(?<!\{)\{([a-zA-Z_][a-zA-Z0-9_]*)\}(?!\})")
EMPTY_VAR_RE = re.compile(r"\{\{\s*\}\}|\$\{\s*\}")
INVALID_VAR_RE = re.compile(r"\{\{([^}]*)\}\}")

UNTRUSTED_VAR_KEYWORDS = (
    "user",
    "input",
    "query",
    "prompt",
    "message",
    "document",
    "doc",
    "text",
    "content",
    "payload",
    "body",
    "html",
    "email",
    "comment",
    "ticket",
    "transcript",
    "review",
    "snippet",
    "diff",
    "feedback",
    "untrusted",
    "external",
    "raw",
)

_ROLE_LINE_RE = re.compile(
    r"^\s*(?:you\s+are\b|act\s+as\b|assume\s+the\s+role\s+of\b|role\s*:)",
    re.IGNORECASE,
)
_OUTPUT_HEADING_RE = re.compile(
    r"^\s*(?:#{1,4}\s*output(?:\s+format|\s+contract|\s+schema)?|"
    r"output(?:\s+format|\s+contract|\s+schema)?\s*:|"
    r"<output(?:_format|_contract|_schema)?>)",
    re.IGNORECASE,
)
_CONSTRAINT_LINE_RE = re.compile(
    r"^\s*(?:[-*]|\d+[.)])?\s*(?:must\b|do\s+not\b|don't\b|never\b|always\b|"
    r"ensure\b|avoid\b|only\b|strictly\b|limit\b|keep\b|maximum\b|at\s+most\b|at\s+least\b)",
    re.IGNORECASE,
)
_SECTION_HEADING_RE = re.compile(r"^\s*#{1,4}\s+(.+?)\s*$")
_XML_SECTION_OPEN_RE = re.compile(r"^\s*<([a-zA-Z][a-zA-Z0-9_-]*)>\s*$")
_XML_SECTION_CLOSE_RE = re.compile(r"^\s*</([a-zA-Z][a-zA-Z0-9_-]*)>\s*$")


def compute_spec_hash(text: str) -> str:
    """Return a short deterministic SHA-256 fingerprint for normalized prompt text."""
    normalized = "\n".join(
        line.rstrip() for line in text.replace("\r\n", "\n").splitlines()
    ).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def estimate_tokens(text: str) -> int:
    """Deterministic offline token estimate (~BPE word/punctuation heuristic)."""
    if not text.strip():
        return 0
    # Split into words, numbers, and standalone punctuation runs.
    pieces = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)
    total = 0.0
    for piece in pieces:
        if len(piece) <= 4:
            total += 1.0
        else:
            total += max(1.0, len(piece) / 3.8)
    return max(1, int(round(total)))


def is_untrusted_var_name(name: str) -> bool:
    """Return True if a variable name likely carries untrusted user or external text."""
    lower = name.lower()
    tokens = re.split(r"[_.-]+", lower)
    return any(tok in UNTRUSTED_VAR_KEYWORDS for tok in tokens) or any(
        kw in lower for kw in ("user_input", "raw_text", "external_", "untrusted")
    )


def find_placeholder_occurrences(text: str) -> list[dict[str, Any]]:
    """Find template placeholders with syntax kind and 1-based line numbers.

    Skips fenced code blocks that look like JSON examples to avoid false positives
    on single-brace JSON object literals like {"status": "ok"}.
    """
    occurrences: list[dict[str, Any]] = []
    in_code_fence = False
    fence_lang = ""

    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_code_fence:
                in_code_fence = True
                fence_lang = stripped[3:].strip().lower()
            else:
                in_code_fence = False
                fence_lang = ""
            continue

        # Always detect {{var}} and ${var}, even inside fenced blocks.
        for match in MUSTACHE_VAR_RE.finditer(line):
            occurrences.append(
                {
                    "name": match.group(1),
                    "syntax": "mustache",
                    "raw": match.group(0),
                    "line": line_no,
                }
            )
        for match in DOLLAR_BRACE_VAR_RE.finditer(line):
            occurrences.append(
                {
                    "name": match.group(1),
                    "syntax": "dollar_brace",
                    "raw": match.group(0),
                    "line": line_no,
                }
            )

        # Detect {var} outside JSON/code blocks and avoiding JSON key patterns.
        if not (in_code_fence and fence_lang in {"json", "jsonc", "yaml", "yml", "python", "js"}):
            # Mask out already-matched mustache/dollar-brace spans before scanning single braces.
            masked = MUSTACHE_VAR_RE.sub(lambda m: " " * len(m.group(0)), line)
            masked = DOLLAR_BRACE_VAR_RE.sub(lambda m: " " * len(m.group(0)), masked)
            for match in SINGLE_BRACE_VAR_RE.finditer(masked):
                # Ignore JSON-like or format specifiers such as {"a": 1}
                candidate = match.group(1)
                occurrences.append(
                    {
                        "name": candidate,
                        "syntax": "single_brace",
                        "raw": match.group(0),
                        "line": line_no,
                    }
                )
    return occurrences


def normalize_placeholders(text: str) -> str:
    """Normalize ${var} and standalone {var} template placeholders to canonical {{var}}."""
    out_lines: list[str] = []
    in_code_fence = False
    fence_lang = ""

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_code_fence:
                in_code_fence = True
                fence_lang = stripped[3:].strip().lower()
            else:
                in_code_fence = False
                fence_lang = ""
            out_lines.append(line)
            continue

        updated = DOLLAR_BRACE_VAR_RE.sub(r"{{\1}}", line)
        updated = MUSTACHE_VAR_RE.sub(r"{{\1}}", updated)
        if not (in_code_fence and fence_lang in {"json", "jsonc", "yaml", "yml", "python", "js"}):
            # Replace {var} only when not part of {{var}}.
            updated = SINGLE_BRACE_VAR_RE.sub(r"{{\1}}", updated)
        out_lines.append(updated)

    result = "\n".join(out_lines)
    if text.endswith("\n"):
        result += "\n"
    return result


def _parse_variable_spec(name: str, raw: Any, line_no: int) -> VariableSpec:
    if isinstance(raw, dict):
        enum_raw = raw.get("enum") or []
        enum_list = list(enum_raw) if isinstance(enum_raw, list) else []
        untrusted = raw.get("untrusted")
        if untrusted is None:
            untrusted = is_untrusted_var_name(name)
        return VariableSpec(
            name=name,
            var_type=str(raw.get("type", "string")).lower(),
            required=bool(raw.get("required", True)),
            description=str(raw.get("description", "") or ""),
            default=raw.get("default"),
            untrusted=bool(untrusted),
            enum=enum_list,
            pattern=str(raw["pattern"]) if raw.get("pattern") is not None else None,
            line=line_no,
        )
    if isinstance(raw, str):
        return VariableSpec(
            name=name,
            var_type="string",
            required=True,
            description=raw,
            untrusted=is_untrusted_var_name(name),
            line=line_no,
        )
    return VariableSpec(
        name=name,
        var_type="string",
        required=True,
        untrusted=is_untrusted_var_name(name),
        line=line_no,
    )


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if item is not None and str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [line.strip() for line in value.splitlines() if line.strip()]
    return [str(value).strip()]


def load_yaml_spec(text: str, source_path: str | None = None) -> PromptSpec:
    """Parse a YAML prompt specification string into a PromptSpec."""
    data, line_map = loads_yaml_with_lines(text)
    if not isinstance(data, dict):
        raise YAMLParseError("Prompt specification root must be a YAML mapping", line=1)

    default_name = Path(source_path).stem if source_path else "untitled-prompt"
    name = str(data.get("name") or default_name).strip()
    version = str(data.get("version") or "1.0.0").strip()
    description = str(data.get("description") or "").strip()
    role = str(data.get("role") or data.get("system") or "").strip()
    task = str(data.get("task") or data.get("prompt") or data.get("template") or "").strip()
    context = str(data.get("context") or "").strip()
    instructions = _as_str_list(data.get("instructions") or data.get("steps"))
    constraints = _as_str_list(data.get("constraints") or data.get("rules"))
    injection_policy = str(
        data.get("injection_policy") or data.get("security_boundary") or ""
    ).strip()

    variables: dict[str, VariableSpec] = {}
    raw_vars = data.get("variables") or data.get("inputs") or {}
    if isinstance(raw_vars, dict):
        for var_name, var_def in raw_vars.items():
            var_key = str(var_name).strip()
            v_line = (
                line_map.get(f"variables.{var_key}")
                or line_map.get(f"inputs.{var_key}")
                or line_map.get("variables", 1)
            )
            variables[var_key] = _parse_variable_spec(var_key, var_def, v_line)
    elif isinstance(raw_vars, list):
        for idx, item in enumerate(raw_vars):
            if isinstance(item, dict) and item.get("name"):
                var_key = str(item["name"]).strip()
                v_line = line_map.get(f"variables[{idx}].name", line_map.get("variables", 1))
                variables[var_key] = _parse_variable_spec(var_key, item, v_line)
            elif isinstance(item, str) and item.strip():
                var_key = item.strip()
                variables[var_key] = _parse_variable_spec(var_key, {}, line_map.get("variables", 1))

    raw_output = (
        data.get("output_contract") or data.get("output") or data.get("output_format") or {}
    )
    output_line = (
        line_map.get("output_contract") or line_map.get("output") or line_map.get("output_format")
    )
    if isinstance(raw_output, dict):
        schema_val = raw_output.get("schema") or raw_output.get("fields") or {}
        output_contract = OutputContract(
            format=str(raw_output.get("format") or "").strip(),
            description=str(raw_output.get("description") or "").strip(),
            schema=schema_val if isinstance(schema_val, dict) else {},
            rules=_as_str_list(raw_output.get("rules")),
            example=str(raw_output.get("example") or "").strip(),
            line=output_line,
        )
    elif isinstance(raw_output, str) and raw_output.strip():
        output_contract = OutputContract(
            format="",
            description=raw_output.strip(),
            line=output_line,
        )
    else:
        output_contract = OutputContract()

    examples: list[dict[str, str]] = []
    raw_examples = data.get("examples") or []
    if isinstance(raw_examples, list):
        for item in raw_examples:
            if isinstance(item, dict):
                ex_in = str(item.get("input", "")).strip()
                ex_out = str(item.get("output", "")).strip()
                if ex_in or ex_out:
                    examples.append({"input": ex_in, "output": ex_out})

    metadata_raw = data.get("metadata")
    metadata = dict(metadata_raw) if isinstance(metadata_raw, dict) else {}

    return PromptSpec(
        name=name,
        version=version,
        description=description,
        role=role,
        task=task,
        context=context,
        instructions=instructions,
        constraints=constraints,
        variables=variables,
        output_contract=output_contract,
        examples=examples,
        injection_policy=injection_policy,
        metadata=metadata,
        raw_text=text,
        source_format="yaml",
        source_path=source_path,
        line_map=line_map,
        spec_hash=compute_spec_hash(text),
    )


def _extract_sections_from_raw(text: str) -> dict[str, list[str]]:
    """Extract Markdown headings or XML blocks from raw prompt text."""
    sections: dict[str, list[str]] = {"_preamble": []}
    current_key = "_preamble"
    xml_stack: list[str] = []

    for line in text.splitlines():
        md_match = _SECTION_HEADING_RE.match(line)
        open_match = _XML_SECTION_OPEN_RE.match(line)
        close_match = _XML_SECTION_CLOSE_RE.match(line)

        if md_match and not xml_stack:
            current_key = md_match.group(1).strip().lower()
            sections.setdefault(current_key, [])
            continue
        if open_match:
            tag = open_match.group(1).lower()
            xml_stack.append(tag)
            current_key = tag
            sections.setdefault(current_key, [])
            continue
        if close_match and xml_stack and close_match.group(1).lower() == xml_stack[-1]:
            xml_stack.pop()
            current_key = xml_stack[-1] if xml_stack else "_preamble"
            continue

        sections.setdefault(current_key, []).append(line)

    return sections


def _bucket_section_name(key: str) -> str:
    k = key.lower().replace("-", "_").replace(" ", "_")
    if any(tok in k for tok in ("role", "persona", "system", "identity")):
        return "role"
    if any(tok in k for tok in ("context", "background")):
        return "context"
    if any(tok in k for tok in ("constraint", "rule", "guardrail", "limit")):
        return "constraints"
    if any(tok in k for tok in ("output", "format", "schema", "response")):
        return "output"
    if any(tok in k for tok in ("security", "injection", "boundary", "untrusted")):
        return "injection_policy"
    if any(tok in k for tok in ("instruction", "step", "procedure", "workflow")):
        return "instructions"
    if any(tok in k for tok in ("example", "few_shot")):
        return "examples"
    if any(tok in k for tok in ("task", "goal", "objective", "prompt")):
        return "task"
    return "other"


def extract_spec_from_raw(text: str, source_path: str | None = None) -> PromptSpec:
    """Heuristically parse raw prompt text into a normalized PromptSpec."""
    default_name = Path(source_path).stem if source_path else "untitled-prompt"
    sections = _extract_sections_from_raw(text)

    role_lines: list[str] = []
    task_lines: list[str] = []
    context_lines: list[str] = []
    instruction_items: list[str] = []
    constraint_items: list[str] = []
    output_lines: list[str] = []
    injection_lines: list[str] = []

    has_structured_sections = any(k != "_preamble" for k in sections)

    if has_structured_sections:
        for sec_key, lines in sections.items():
            body = [ln for ln in lines if ln.strip()]
            if not body:
                continue
            if sec_key == "_preamble":
                for ln in body:
                    if not role_lines and _ROLE_LINE_RE.match(ln):
                        role_lines.append(ln.strip())
                    else:
                        task_lines.append(ln.strip())
                continue
            bucket = _bucket_section_name(sec_key)
            if bucket == "role":
                role_lines.extend(ln.strip() for ln in body)
            elif bucket == "context":
                context_lines.extend(ln.strip() for ln in body)
            elif bucket == "instructions":
                for ln in body:
                    cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", ln).strip()
                    if cleaned:
                        instruction_items.append(cleaned)
            elif bucket == "constraints":
                for ln in body:
                    cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", ln).strip()
                    if cleaned:
                        constraint_items.append(cleaned)
            elif bucket == "output":
                output_lines.extend(lines)
            elif bucket == "injection_policy":
                injection_lines.extend(ln.strip() for ln in body)
            elif bucket != "examples":
                task_lines.extend(ln.strip() for ln in body)
    else:
        # Unstructured raw prompt: classify line by line.
        in_output_block = False
        for ln in text.splitlines():
            stripped = ln.strip()
            if not stripped:
                in_output_block = False
                continue
            if not role_lines and _ROLE_LINE_RE.match(stripped):
                role_lines.append(stripped)
                continue
            if _OUTPUT_HEADING_RE.match(stripped) or re.search(
                r"\b(?:return|output|respond\s+with|format\s+as)\b.*\b(?:json|yaml|markdown|csv|xml|table)\b",
                stripped,
                re.IGNORECASE,
            ):
                output_lines.append(stripped)
                in_output_block = True
                continue
            if in_output_block and (
                stripped.startswith("{")
                or stripped.startswith("}")
                or stripped.startswith('"')
                or stripped.startswith("-")
            ):
                output_lines.append(stripped)
                continue
            if _CONSTRAINT_LINE_RE.match(stripped):
                cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", stripped).strip()
                constraint_items.append(cleaned)
                continue
            if re.match(r"^\s*(?:[-*]|\d+[.)])\s+", ln):
                cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", stripped).strip()
                instruction_items.append(cleaned)
            else:
                task_lines.append(stripped)

    # Detect variables from placeholders.
    variables: dict[str, VariableSpec] = {}
    for occ in find_placeholder_occurrences(text):
        var_name = occ["name"]
        if var_name not in variables:
            variables[var_name] = VariableSpec(
                name=var_name,
                var_type="string",
                required=True,
                untrusted=is_untrusted_var_name(var_name),
                line=occ["line"],
            )

    output_text = "\n".join(output_lines).strip()
    detected_format = ""
    if output_text:
        for fmt in ("json", "yaml", "xml", "markdown", "csv", "text"):
            if re.search(rf"\b{fmt}\b", output_text, re.IGNORECASE):
                detected_format = fmt
                break

    return PromptSpec(
        name=default_name,
        version="1.0.0",
        role="\n".join(role_lines).strip(),
        task="\n".join(task_lines).strip(),
        context="\n".join(context_lines).strip(),
        instructions=instruction_items,
        constraints=constraint_items,
        variables=variables,
        output_contract=OutputContract(
            format=detected_format,
            description=output_text,
        ),
        injection_policy="\n".join(injection_lines).strip(),
        raw_text=text,
        source_format="raw",
        source_path=source_path,
        spec_hash=compute_spec_hash(text),
    )


def _looks_like_yaml_spec(text: str) -> bool:
    """Detect whether raw text without a .yaml path is actually a YAML prompt spec."""
    spec_keys = {
        "role",
        "task",
        "prompt",
        "template",
        "variables",
        "output_contract",
        "instructions",
    }
    found: set[str] = set()
    for line in text.splitlines()[:25]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" in stripped and not stripped.startswith(("-", "<", "#", "{")):
            key = stripped.split(":", 1)[0].strip()
            if key in spec_keys or key in {"name", "version", "constraints", "output"}:
                found.add(key)
    return len(found) >= 2 and bool(found & spec_keys)


def load_spec_from_text(
    text: str,
    source_path: str | None = None,
    force_format: str | None = None,
) -> PromptSpec:
    """Load a PromptSpec from text, auto-detecting YAML vs raw prompt."""
    fmt = force_format
    if fmt is None:
        if (
            source_path and Path(source_path).suffix.lower() in {".yaml", ".yml"}
        ) or _looks_like_yaml_spec(text):
            fmt = "yaml"
        else:
            fmt = "raw"

    if fmt == "yaml":
        return load_yaml_spec(text, source_path=source_path)
    return extract_spec_from_raw(text, source_path=source_path)


def load_spec(path: str | Path, force_format: str | None = None) -> PromptSpec:
    """Read a file from disk and parse it into a PromptSpec."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    return load_spec_from_text(text, source_path=str(file_path), force_format=force_format)


def spec_body_text(spec: PromptSpec) -> str:
    """Return the combined prompt body text of a YAML spec for text-level checks."""
    if spec.source_format == "raw":
        return spec.raw_text
    parts: list[str] = []
    if spec.role:
        parts.append(spec.role)
    if spec.context:
        parts.append(spec.context)
    if spec.task:
        parts.append(spec.task)
    if spec.instructions:
        parts.extend(spec.instructions)
    if spec.constraints:
        parts.extend(spec.constraints)
    if spec.injection_policy:
        parts.append(spec.injection_policy)
    if spec.output_contract.description:
        parts.append(spec.output_contract.description)
    if spec.output_contract.rules:
        parts.extend(spec.output_contract.rules)
    return "\n".join(parts)
