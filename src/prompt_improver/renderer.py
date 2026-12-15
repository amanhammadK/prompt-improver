"""Template variable validator and prompt renderer against JSON payloads."""

from __future__ import annotations

import json
import re
from typing import Any

from prompt_improver.compiler import compile_prompt
from prompt_improver.models import PromptSpec, RenderResult, VariableSpec
from prompt_improver.spec import (
    DOLLAR_BRACE_VAR_RE,
    MUSTACHE_VAR_RE,
    SINGLE_BRACE_VAR_RE,
    find_placeholder_occurrences,
)


def _check_value_type(value: Any, expected_type: str) -> bool:
    t = expected_type.lower().strip()
    if t in {"any", ""}:
        return True
    if t in {"str", "string"}:
        return isinstance(value, str)
    if t in {"int", "integer"}:
        return isinstance(value, int) and not isinstance(value, bool)
    if t in {"float", "number"}:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t in {"bool", "boolean"}:
        return isinstance(value, bool)
    if t in {"list", "array"}:
        return isinstance(value, list)
    if t in {"dict", "object", "map"}:
        return isinstance(value, dict)
    return True


def _serialize_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return str(value)


def _escape_closing_tag(text: str, var_name: str) -> str:
    """Neutralize attempts inside untrusted values to close their own XML wrapper tag."""
    pattern = re.compile(rf"</\s*{re.escape(var_name)}\s*>", re.IGNORECASE)
    return pattern.sub(f"&lt;/{var_name}&gt;", text)


def _has_tag_breakout(text: str, var_name: str) -> bool:
    return bool(re.search(rf"</\s*{re.escape(var_name)}\s*>", text, re.IGNORECASE))


def render_prompt(
    spec: PromptSpec,
    payload: dict[str, Any],
    target: str = "auto",
    strict: bool = False,
    escape_delimiters: bool = False,
) -> RenderResult:
    """Validate payload values against spec variables and render the prompt template.

    Parameters
    ----------
    spec:
        Parsed PromptSpec (from raw prompt or YAML spec).
    payload:
        Dictionary of variable values loaded from JSON or CLI overrides.
    target:
        'auto' (render raw text for raw specs, compiled XML for YAML specs),
        'raw', 'xml', or 'markdown'.
    strict:
        Treat extra/unknown payload keys as validation errors instead of warnings.
    escape_delimiters:
        Escape closing XML tags (e.g. `</user_input>`) inside untrusted variable values.
    """
    if not isinstance(payload, dict):
        return RenderResult(
            rendered="",
            valid=False,
            errors=[
                "Variable payload must be a JSON object (mapping of variable names to values)."
            ],
        )

    effective_target = target
    if effective_target == "auto":
        effective_target = "xml" if spec.source_format == "yaml" else "raw"

    if effective_target == "raw":
        template_text = spec.raw_text
    elif effective_target in {"xml", "markdown"}:
        template_text = compile_prompt(spec, target=effective_target)
    else:
        return RenderResult(
            rendered="",
            valid=False,
            errors=[f"Unsupported render target: {target!r}"],
        )

    occurrences = find_placeholder_occurrences(template_text)
    template_vars = sorted({occ["name"] for occ in occurrences})

    # Merge declared specs and template-discovered variables.
    all_specs: dict[str, VariableSpec] = dict(spec.variables)
    for var_name in template_vars:
        if var_name not in all_specs:
            all_specs[var_name] = VariableSpec(name=var_name, var_type="any", required=True)

    errors: list[str] = []
    warnings: list[str] = []
    missing_variables: list[str] = []
    resolved_values: dict[str, str] = {}

    for var_name, vspec in sorted(all_specs.items()):
        if var_name in payload and payload[var_name] is not None:
            raw_val = payload[var_name]
        elif vspec.default is not None:
            raw_val = vspec.default
        else:
            if vspec.required:
                missing_variables.append(var_name)
                errors.append(
                    f"Missing required variable: '{var_name}' (expected {vspec.var_type})."
                )
            else:
                resolved_values[var_name] = ""
            continue

        if not _check_value_type(raw_val, vspec.var_type):
            errors.append(
                f"Variable '{var_name}' has invalid type {type(raw_val).__name__}; "
                f"expected '{vspec.var_type}'."
            )
            continue

        if vspec.required and isinstance(raw_val, str) and not raw_val.strip():
            errors.append(f"Required string variable '{var_name}' must not be empty.")
            continue

        if vspec.enum and raw_val not in vspec.enum:
            errors.append(
                f"Variable '{var_name}' value {raw_val!r} is not in allowed enum {vspec.enum!r}."
            )
            continue

        if vspec.pattern and isinstance(raw_val, str):
            try:
                if re.search(vspec.pattern, raw_val) is None:
                    errors.append(
                        f"Variable '{var_name}' value {raw_val!r} does not match pattern {vspec.pattern!r}."
                    )
                    continue
            except re.error as exc:
                errors.append(
                    f"Variable '{var_name}' has invalid regex pattern {vspec.pattern!r}: {exc}"
                )
                continue

        serialized = _serialize_value(raw_val)
        if vspec.untrusted and _has_tag_breakout(serialized, var_name):
            if escape_delimiters:
                serialized = _escape_closing_tag(serialized, var_name)
                warnings.append(
                    f"Escaped closing delimiter tag inside untrusted variable '{var_name}'."
                )
            else:
                warnings.append(
                    f"Untrusted variable '{var_name}' contains closing tag '</{var_name}>'; "
                    "pass --escape-delimiters to neutralize delimiter breakout."
                )

        resolved_values[var_name] = serialized

    unused_payload_keys = sorted(k for k in payload if k not in all_specs)
    for extra in unused_payload_keys:
        msg = f"Payload key '{extra}' is not declared or referenced in the prompt template."
        if strict:
            errors.append(msg)
        else:
            warnings.append(msg)

    if errors:
        return RenderResult(
            rendered="",
            valid=False,
            errors=errors,
            warnings=warnings,
            used_variables=template_vars,
            missing_variables=missing_variables,
            unused_payload_keys=unused_payload_keys,
        )

    # Perform deterministic substitution across supported placeholder syntaxes.
    def _replace_match(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in resolved_values:
            return resolved_values[key]
        return match.group(0)

    rendered = MUSTACHE_VAR_RE.sub(_replace_match, template_text)
    rendered = DOLLAR_BRACE_VAR_RE.sub(_replace_match, rendered)
    if effective_target == "raw":
        rendered = SINGLE_BRACE_VAR_RE.sub(_replace_match, rendered)

    return RenderResult(
        rendered=rendered,
        valid=True,
        errors=[],
        warnings=warnings,
        used_variables=template_vars,
        missing_variables=[],
        unused_payload_keys=unused_payload_keys,
    )
