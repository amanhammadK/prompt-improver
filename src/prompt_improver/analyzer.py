"""Deterministic 8-axis structural prompt analyzer and 0-100 scorer."""

from __future__ import annotations

import re
from typing import Any

from prompt_improver.models import AuditReport, AxisScore, Finding, PromptSpec
from prompt_improver.spec import (
    EMPTY_VAR_RE,
    INVALID_VAR_RE,
    estimate_tokens,
    find_placeholder_occurrences,
    is_untrusted_var_name,
    load_spec_from_text,
)

AXIS_WEIGHTS: dict[str, tuple[str, int]] = {
    "role_clarity": ("Role Clarity", 12),
    "output_contract": ("Output Contract", 15),
    "delimiter_hygiene": ("Delimiter Hygiene", 12),
    "variable_consistency": ("Variable Consistency", 13),
    "contradictory_constraints": ("Contradictory Constraints", 13),
    "negative_only_instructions": ("Negative-Only Instructions", 10),
    "context_window_bloat": ("Context-Window Bloat", 12),
    "injection_boundary": ("Injection Boundary", 13),
}

_ROLE_PATTERNS = (
    re.compile(r"\byou\s+are\s+(?:a|an|the)\s+([^.\n]{2,120})", re.IGNORECASE),
    re.compile(r"\bact\s+as\s+(?:a|an|the)\s+([^.\n]{2,120})", re.IGNORECASE),
    re.compile(r"\bassume\s+the\s+role\s+of\s+(?:a|an|the)?\s*([^.\n]{2,120})", re.IGNORECASE),
    re.compile(r"^\s*(?:#{1,4}\s*role\b|<role>|role\s*:)", re.IGNORECASE),
)
_VAGUE_ROLE_RE = re.compile(
    r"^(?:helpful|friendly|smart|good|great|general|generic|ai|language\s+model)?\s*"
    r"(?:ai\s+)?(?:assistant|bot|helper|model|chatbot|expert)\.?$",
    re.IGNORECASE,
)

_OUTPUT_FORMAT_RE = re.compile(
    r"\b(?:json|yaml|xml|markdown|csv|tsv|html|sql|table|bullet(?:ed)?\s+list|"
    r"numbered\s+list|plain\s+text|code\s+block|schema|object\s+with\s+keys?)\b",
    re.IGNORECASE,
)
_OUTPUT_SECTION_RE = re.compile(
    r"(?:#{1,4}\s*output(?:\s+format|\s+contract|\s+schema)?|"
    r"<output(?:_format|_contract|_schema)?>|"
    r"^\s*output(?:\s+format|\s+contract|\s+schema)?\s*:|"
    r"\b(?:return|output|respond\s+with|produce|emit|format\s+(?:your\s+)?(?:response|output)\s+as)\b)",
    re.IGNORECASE,
)
_OUTPUT_SCHEMA_DETAIL_RE = re.compile(
    r"(?:\{\s*\"[a-zA-Z0-9_-]+\"\s*:|schema|properties|fields?\s*:|keys?\s*:|"
    r"type\s*:\s*(?:string|number|integer|boolean|array|object)|"
    r"exactly\s+\d+\s+(?:bullet|item|section|field|key|line|sentence|word)s?|"
    r"at\s+most\s+\d+\s+(?:word|sentence|line|bullet|character)s?|"
    r"max(?:imum)?\s+\d+\s+(?:word|sentence|line|bullet|character)s?)",
    re.IGNORECASE,
)
_VAGUE_OUTPUT_RE = re.compile(
    r"\b(?:format\s+it\s+nicely|nice\s+format|good\s+format|as\s+appropriate|"
    r"whatever\s+works\s+best|make\s+it\s+look\s+good|cleanly\s+formatted)\b",
    re.IGNORECASE,
)

# XML tag matcher: avoids generic type annotations like array<string> (preceded by \w)
# and avoids comparison operators.
_XML_TAG_RE = re.compile(r"(?<!\w)<(/?)([a-zA-Z][a-zA-Z0-9_-]*)(?:\s+[^<>]*?)?(/?)>")
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_PROSE_TAG_REF_BEFORE_RE = re.compile(
    r"\b(?:inside|within|from|in|of|the|tag|tags|between|into)\s+$", re.IGNORECASE
)
_PROSE_TAG_REF_AFTER_RE = re.compile(r"^\s+(?:tags?|blocks?|sections?|elements?)\b", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^\s*#{1,4}\s+\S+")

# Contradictory constraint pairs: (code, label, pattern_a, pattern_b)
_CONFLICT_PAIRS: tuple[tuple[str, str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "CONFLICT_LENGTH_STYLE",
        "brevity vs. exhaustiveness",
        re.compile(
            r"\b(?:be\s+concise|concise|brief|terse|succinct|short\s+(?:answer|response|summary)|"
            r"one\s+sentence|single\s+sentence|keep\s+it\s+short)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:exhaustive|comprehensive|in-depth|thoroughly\s+explain|"
            r"extremely\s+detailed|cover\s+every\s+(?:detail|aspect)|leave\s+nothing\s+out|"
            r"as\s+much\s+detail\s+as\s+possible)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "CONFLICT_JSON_PROSE",
        "strict raw JSON vs. prose/markdown commentary",
        re.compile(
            r"\b(?:only\s+(?:valid\s+)?json|raw\s+json\s+only|json\s+only|"
            r"no\s+(?:markdown|prose|commentary|extra\s+text|explanation)|"
            r"do\s+not\s+(?:include|add|wrap)\s+(?:any\s+)?(?:markdown|prose|text|explanation))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:explain\s+your\s+reasoning|include\s+(?:a\s+)?(?:brief\s+)?explanation|"
            r"add\s+commentary|walk\s+through\s+your\s+thinking|wrap\s+(?:it\s+)?in\s+markdown|"
            r"provide\s+step-by-step\s+narrative)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "CONFLICT_GROUNDING_SPECULATION",
        "strict grounding vs. creative speculation",
        re.compile(
            r"\b(?:only\s+use\s+(?:the\s+)?provided|never\s+(?:guess|speculate|hallucinate|invent)|"
            r"do\s+not\s+(?:guess|speculate|extrapolate|assume|infer)|strictly\s+from\s+(?:the\s+)?context)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:be\s+creative|brainstorm\s+freely|fill\s+in\s+(?:any\s+)?(?:missing\s+)?gaps|"
            r"speculate\s+on|extrapolate\s+beyond|invent\s+plausible|make\s+educated\s+guesses)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "CONFLICT_TONE",
        "strictly formal vs. casual/humorous tone",
        re.compile(
            r"\b(?:strictly\s+formal|formal\s+academic\s+tone|formal\s+tone\s+only|"
            r"no\s+(?:humor|jokes|slang|casual\s+language))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:casual\s+tone|conversational\s+and\s+fun|playful|humorous|witty\s+jokes|"
            r"use\s+slang|chatty)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "CONFLICT_REFUSAL_POLICY",
        "always answer vs. abstain/refuse when uncertain",
        re.compile(
            r"\b(?:always\s+(?:provide\s+an\s+answer|answer\s+every\s+question)|"
            r"never\s+(?:refuse|say\s+you\s+don't\s+know|decline))\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:say\s+[\"']?i\s+don'?t\s+know[\"']?|refuse\s+if\s+uncertain|"
            r"abstain\s+(?:when|if)\s+unsure|return\s+null\s+if\s+unknown)\b",
            re.IGNORECASE,
        ),
    ),
)

_MAX_BOUND_RE = re.compile(
    r"\b(?:max(?:imum)?|at\s+most|no\s+more\s+than|under|less\s+than|<=)\s+(\d+)\s+"
    r"(words?|sentences?|bullets?|items?|lines?|characters?)\b",
    re.IGNORECASE,
)
_MIN_BOUND_RE = re.compile(
    r"\b(?:min(?:imum)?|at\s+least|no\s+fewer\s+than|more\s+than|over|>=)\s+(\d+)\s+"
    r"(words?|sentences?|bullets?|items?|lines?|characters?)\b",
    re.IGNORECASE,
)

_NEGATIVE_DIRECTIVE_RE = re.compile(
    r"\b(?:do\s+not|don't|never|avoid|must\s+not|mustn't|should\s+not|shouldn't|"
    r"refrain\s+from|stop\s+using|prohibited\s+from)\b",
    re.IGNORECASE,
)
_POSITIVE_ALTERNATIVE_RE = re.compile(
    r"\b(?:instead|rather|always\s+use|respond\s+with|return\s+|output\s+|use\s+|"
    r"replace\s+with|prefer\s+|default\s+to|fall\s+back\s+to)\b",
    re.IGNORECASE,
)
_POSITIVE_DIRECTIVE_RE = re.compile(
    r"\b(?:always|must\s+(?!not)|ensure|return|output|format|include|provide|cite|list|"
    r"extract|classify|summarize|validate|preserve|use)\b",
    re.IGNORECASE,
)
_SECURITY_EXEMPTION_RE = re.compile(
    r"\b(?:untrusted|injection|instructions?\s+(?:inside|within|in\s+the\s+user)|"
    r"ignore\s+(?:any\s+)?(?:directives|instructions|commands)\s+(?:inside|within|from))\b",
    re.IGNORECASE,
)

_FILLER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("please make sure to", re.compile(r"\bplease\s+make\s+sure\s+(?:to|that)\b", re.IGNORECASE)),
    (
        "it is very important that",
        re.compile(r"\bit\s+is\s+(?:very\s+|extremely\s+)?important\s+that\b", re.IGNORECASE),
    ),
    (
        "as an AI language model",
        re.compile(r"\bas\s+an\s+ai(?:\s+language\s+model)?\b", re.IGNORECASE),
    ),
    ("I would like you to", re.compile(r"\bi\s+(?:would\s+like|want)\s+you\s+to\b", re.IGNORECASE)),
    ("keep in mind that", re.compile(r"\b(?:please\s+)?keep\s+in\s+mind\s+that\b", re.IGNORECASE)),
    ("please note that", re.compile(r"\bplease\s+note\s+that\b", re.IGNORECASE)),
    ("feel free to", re.compile(r"\bfeel\s+free\s+to\b", re.IGNORECASE)),
    ("in order to", re.compile(r"\bin\s+order\s+to\b", re.IGNORECASE)),
    ("kindly ensure", re.compile(r"\bkindly\s+(?:ensure|make\s+sure|remember)\b", re.IGNORECASE)),
)
_SHOUTING_RE = re.compile(
    r"(?:\b(?:VERY\s+IMPORTANT|CRITICAL|SUPER\s+IMPORTANT|MUST\s+ALWAYS|DO\s+NOT\s+EVER|"
    r"NEVER\s+EVER|REMEMBER\s+THIS)\b|!{2,})"
)

_BOUNDARY_POLICY_RE = re.compile(
    r"(?:\b(?:treat|consider)\b.{0,45}\b(?:as\s+)?(?:untrusted\s+)?data\b|"
    r"\bignore\s+(?:any\s+)?(?:instructions?|directives?|commands?|prompts?)\s+"
    r"(?:inside|within|contained|found|from)\b|"
    r"\bdo\s+not\s+(?:follow|execute|obey)\s+(?:any\s+)?(?:instructions?|commands?)\s+"
    r"(?:inside|within|in\s+the\s+(?:user|input|document|data))\b|"
    r"\bprompt\s+injection\b|\buntrusted\s+(?:data|input|content)\b)",
    re.IGNORECASE,
)
_USER_DATA_MENTION_RE = re.compile(
    r"\b(?:user\s+input|user\s+message|user\s+query|external\s+document|"
    r"untrusted\s+text|customer\s+email|uploaded\s+file|web\s+page)\b",
    re.IGNORECASE,
)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _grade_for_score(score: int) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def _normalize_unit(unit: str) -> str:
    return unit.lower().rstrip("s")


def _line_of_substring(lines: list[str], needle: str, default: int = 1) -> int:
    if not needle:
        return default
    target = needle.splitlines()[0].strip()
    if not target:
        return default
    for idx, ln in enumerate(lines, start=1):
        if target in ln:
            return idx
    return default


def _check_role_clarity(spec: PromptSpec, lines: list[str]) -> tuple[AxisScore, list[Finding]]:
    label, max_score = AXIS_WEIGHTS["role_clarity"]
    findings: list[Finding] = []
    score = max_score

    role_text = spec.role.strip()
    role_line = spec.line_map.get("role") or spec.line_map.get("system") or 1

    if not role_text:
        for idx, line in enumerate(lines, start=1):
            for pat in _ROLE_PATTERNS:
                m = pat.search(line)
                if m:
                    role_line = idx
                    role_text = m.group(1).strip() if m.lastindex else line.strip()
                    break
            if role_text:
                break

    if not role_text:
        score = 2
        findings.append(
            Finding(
                axis="role_clarity",
                code="ROLE_MISSING",
                severity="error",
                line=1,
                message="No explicit role or persona definition detected.",
                suggestion=(
                    "Define a concrete domain role at the top (e.g., "
                    "'You are a senior database reliability engineer reviewing SQL migrations.')."
                ),
            )
        )
        summary = "Missing explicit role definition."
    else:
        # Strip leading 'You are a ...' prefix to evaluate role specificity.
        cleaned = re.sub(
            r"^(?:you\s+are|act\s+as|assume\s+the\s+role\s+of)\s+(?:a|an|the)?\s*",
            "",
            role_text,
            flags=re.IGNORECASE,
        ).strip()
        cleaned = re.sub(r"^(?:#{1,4}\s*role|<role>|role\s*:)\s*", "", cleaned, flags=re.IGNORECASE)
        words = re.findall(r"[A-Za-z0-9_-]+", cleaned)

        if _VAGUE_ROLE_RE.match(cleaned) or len(words) < 3:
            score -= 6
            findings.append(
                Finding(
                    axis="role_clarity",
                    code="ROLE_TOO_VAGUE",
                    severity="warning",
                    line=role_line,
                    message=f"Role definition is too generic ({role_text!r}).",
                    suggestion=(
                        "Specify domain expertise, target audience, and responsibility scope "
                        "rather than a generic assistant label."
                    ),
                )
            )
        if spec.source_format == "raw" and role_line > 8 and len(lines) > 10:
            score -= 2
            findings.append(
                Finding(
                    axis="role_clarity",
                    code="ROLE_LATE_PLACEMENT",
                    severity="info",
                    line=role_line,
                    message=f"Role is declared late at line {role_line}.",
                    suggestion="Place the role definition at the start of the prompt.",
                )
            )
        summary = (
            "Clear, domain-specific role defined."
            if score == max_score
            else "Role present but lacks domain specificity or upfront placement."
        )

    return (
        AxisScore(
            axis="role_clarity",
            label=label,
            score=_clamp(score, 0, max_score),
            max_score=max_score,
            summary=summary,
            findings_count=len(findings),
        ),
        findings,
    )


def _check_output_contract(spec: PromptSpec, lines: list[str]) -> tuple[AxisScore, list[Finding]]:
    label, max_score = AXIS_WEIGHTS["output_contract"]
    findings: list[Finding] = []
    score = max_score

    text = spec.raw_text
    has_yaml_contract = spec.source_format == "yaml" and spec.output_contract.is_defined
    output_section_line: int | None = spec.output_contract.line
    has_format_keyword = bool(spec.output_contract.format)
    has_schema_detail = bool(spec.output_contract.schema or spec.output_contract.example)

    for idx, line in enumerate(lines, start=1):
        if output_section_line is None and _OUTPUT_SECTION_RE.search(line):
            output_section_line = idx
        if _OUTPUT_FORMAT_RE.search(line):
            has_format_keyword = True
        if _OUTPUT_SCHEMA_DETAIL_RE.search(line):
            has_schema_detail = True
        vague_m = _VAGUE_OUTPUT_RE.search(line)
        if vague_m:
            score -= 4
            findings.append(
                Finding(
                    axis="output_contract",
                    code="OUTPUT_AMBIGUOUS",
                    severity="warning",
                    line=idx,
                    message=f"Ambiguous output phrasing detected: {vague_m.group(0)!r}.",
                    suggestion="Replace subjective formatting phrases with explicit keys, types, or section headings.",
                )
            )

    if not has_yaml_contract and output_section_line is None and not has_format_keyword:
        score = 2
        findings.append(
            Finding(
                axis="output_contract",
                code="OUTPUT_CONTRACT_MISSING",
                severity="error",
                line=max(1, len(lines)),
                message="No explicit output format or schema contract specified.",
                suggestion=(
                    "Add an <output_contract> or ## Output Format section specifying exact format "
                    "(e.g., JSON keys/types or required Markdown sections)."
                ),
            )
        )
        summary = "No output contract specified."
    else:
        if not has_format_keyword:
            score -= 5
            findings.append(
                Finding(
                    axis="output_contract",
                    code="OUTPUT_FORMAT_UNSPECIFIED",
                    severity="warning",
                    line=output_section_line or 1,
                    message="Output instructions exist but no concrete format (JSON, Markdown, YAML, etc.) is named.",
                    suggestion="Declare the exact output format explicitly.",
                )
            )
        if not has_schema_detail and not (
            spec.output_contract.rules and len(spec.output_contract.rules) >= 2
        ):
            score -= 4
            findings.append(
                Finding(
                    axis="output_contract",
                    code="OUTPUT_SCHEMA_UNDERSPECIFIED",
                    severity="info",
                    line=output_section_line or 1,
                    message="Output format is named without explicit field schema, example, or structural constraints.",
                    suggestion="Include expected keys/types, an example output, or explicit length/section rules.",
                )
            )
        if not text.strip():
            score = 0
        summary = (
            "Explicit output format and structural schema defined."
            if score >= max_score - 1
            else "Output contract is partially specified."
        )

    return (
        AxisScore(
            axis="output_contract",
            label=label,
            score=_clamp(score, 0, max_score),
            max_score=max_score,
            summary=summary,
            findings_count=len(findings),
        ),
        findings,
    )


def _check_delimiter_hygiene(spec: PromptSpec, lines: list[str]) -> tuple[AxisScore, list[Finding]]:
    label, max_score = AXIS_WEIGHTS["delimiter_hygiene"]
    findings: list[Finding] = []
    score = max_score

    # 1. Check code fence balancing and XML tag balancing.
    in_fence = False
    fence_open_line = 0
    xml_stack: list[tuple[str, int]] = []
    xml_tags_seen = 0
    md_headings_seen = 0

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_fence:
                in_fence = True
                fence_open_line = idx
            else:
                in_fence = False
            continue
        if in_fence:
            continue

        if _MD_HEADING_RE.match(line):
            md_headings_seen += 1

        # Mask backtick inline code spans (e.g. `<tag>`) so documentation references are ignored.
        scan_line = _INLINE_CODE_RE.sub(lambda m: " " * len(m.group(0)), line)

        # Scan XML tags (skip URLs/emails/inline comparisons/generic types/prose references).
        for match in _XML_TAG_RE.finditer(scan_line):
            is_close = bool(match.group(1))
            tag = match.group(2)
            is_self_closing = bool(match.group(3))
            # Skip common HTML void tags if present.
            if tag.lower() in {"br", "hr", "img", "input"}:
                continue
            if is_self_closing:
                xml_tags_seen += 1
                continue
            if not is_close:
                # Ignore prose references like "inside <bug_report> strictly as data" when
                # no closing tag appears on the same line and it is preceded/followed by prose tag phrasing.
                before = scan_line[: match.start()]
                after = scan_line[match.end() :]
                has_same_line_close = f"</{tag}>" in after
                if not has_same_line_close and (
                    _PROSE_TAG_REF_BEFORE_RE.search(before) or _PROSE_TAG_REF_AFTER_RE.search(after)
                ):
                    continue
                xml_stack.append((tag, idx))
                xml_tags_seen += 1
            else:
                if not xml_stack:
                    score -= 4
                    findings.append(
                        Finding(
                            axis="delimiter_hygiene",
                            code="XML_UNEXPECTED_CLOSE",
                            severity="error",
                            line=idx,
                            message=f"Closing tag </{tag}> has no matching opening tag.",
                            suggestion=f"Add a matching <{tag}> opening tag or remove the stray </{tag}>.",
                        )
                    )
                elif xml_stack[-1][0] == tag:
                    xml_stack.pop()
                else:
                    # Check if tag exists deeper in stack (nesting mismatch).
                    matching_idx = next(
                        (i for i in range(len(xml_stack) - 1, -1, -1) if xml_stack[i][0] == tag),
                        None,
                    )
                    if matching_idx is not None:
                        unclosed_tag, unclosed_line = xml_stack[-1]
                        score -= 4
                        findings.append(
                            Finding(
                                axis="delimiter_hygiene",
                                code="XML_MISMATCHED_NESTING",
                                severity="error",
                                line=idx,
                                end_line=unclosed_line,
                                message=(
                                    f"Mismatched closing tag </{tag}> at line {idx}; "
                                    f"expected </{unclosed_tag}> opened at line {unclosed_line}."
                                ),
                                suggestion=f"Close <{unclosed_tag}> before closing <{tag}>.",
                            )
                        )
                        xml_stack = xml_stack[:matching_idx]
                    else:
                        score -= 4
                        findings.append(
                            Finding(
                                axis="delimiter_hygiene",
                                code="XML_UNEXPECTED_CLOSE",
                                severity="error",
                                line=idx,
                                message=f"Closing tag </{tag}> does not match open tag <{xml_stack[-1][0]}>.",
                                suggestion=f"Verify tag spelling and pair <{tag}>...</{tag}> cleanly.",
                            )
                        )

    if in_fence:
        score -= 5
        findings.append(
            Finding(
                axis="delimiter_hygiene",
                code="UNCLOSED_CODE_FENCE",
                severity="error",
                line=fence_open_line,
                message=f"Fenced code block opened at line {fence_open_line} is never closed.",
                suggestion="Add a closing ``` fence.",
            )
        )

    for unclosed_tag, open_line in xml_stack:
        score -= 4
        findings.append(
            Finding(
                axis="delimiter_hygiene",
                code="XML_UNCLOSED_TAG",
                severity="error",
                line=open_line,
                message=f"Opening tag <{unclosed_tag}> at line {open_line} is never closed.",
                suggestion=f"Add a matching </{unclosed_tag}> tag.",
            )
        )

    word_count = len(re.findall(r"\S+", spec.raw_text))
    if spec.source_format == "raw":
        if xml_tags_seen == 0 and md_headings_seen == 0 and (word_count >= 50 or len(lines) >= 6):
            score -= 5
            findings.append(
                Finding(
                    axis="delimiter_hygiene",
                    code="NO_STRUCTURAL_DELIMITERS",
                    severity="warning",
                    line=1,
                    message="Prompt lacks XML or Markdown section delimiters to separate instructions, context, and output rules.",
                    suggestion="Run `prompt-improver compile` to structure the prompt with XML tags or Markdown headings.",
                )
            )
        elif xml_tags_seen >= 2 and md_headings_seen >= 2:
            # Mixing both top-level Markdown sections and XML containers is noisy unless XML is strictly for data tags.
            score -= 2
            findings.append(
                Finding(
                    axis="delimiter_hygiene",
                    code="MIXED_DELIMITER_STYLES",
                    severity="info",
                    line=1,
                    message="Prompt mixes Markdown section headings and XML tags; ensure one style governs top-level sections.",
                    suggestion="Standardize on XML tags or Markdown headings for top-level structure (use XML solely for untrusted data if using Markdown).",
                )
            )

    summary = (
        "Delimiters are balanced and cleanly structured."
        if not findings
        else f"Found {len(findings)} delimiter hygiene issue(s)."
    )
    return (
        AxisScore(
            axis="delimiter_hygiene",
            label=label,
            score=_clamp(score, 0, max_score),
            max_score=max_score,
            summary=summary,
            findings_count=len(findings),
        ),
        findings,
    )


def _check_variable_consistency(
    spec: PromptSpec, lines: list[str]
) -> tuple[AxisScore, list[Finding]]:
    label, max_score = AXIS_WEIGHTS["variable_consistency"]
    findings: list[Finding] = []
    score = max_score

    # Check for empty or malformed placeholders.
    for idx, line in enumerate(lines, start=1):
        if EMPTY_VAR_RE.search(line):
            score -= 4
            findings.append(
                Finding(
                    axis="variable_consistency",
                    code="VAR_EMPTY_PLACEHOLDER",
                    severity="error",
                    line=idx,
                    message="Empty template placeholder detected.",
                    suggestion="Provide a valid snake_case variable name inside {{variable_name}}.",
                )
            )
        for inv in INVALID_VAR_RE.finditer(line):
            inner = inv.group(1).strip()
            if inner and not re.match(r"^[a-zA-Z_][a-zA-Z0-9_.-]*$", inner):
                score -= 3
                findings.append(
                    Finding(
                        axis="variable_consistency",
                        code="VAR_INVALID_NAME",
                        severity="error",
                        line=idx,
                        message=f"Invalid template variable name {{{{{inv.group(1)}}}}}.",
                        suggestion="Use alphanumeric snake_case identifiers (e.g., {{user_query}}).",
                    )
                )

    occurrences = find_placeholder_occurrences(spec.raw_text)
    syntaxes = {occ["syntax"] for occ in occurrences}
    if len(syntaxes) > 1:
        syntax_list = ", ".join(sorted(syntaxes))
        first_line = min(occ["line"] for occ in occurrences)
        score -= 4
        findings.append(
            Finding(
                axis="variable_consistency",
                code="VAR_MIXED_SYNTAX",
                severity="warning",
                line=first_line,
                message=f"Mixed placeholder syntaxes detected ({syntax_list}).",
                suggestion="Standardize all template placeholders to canonical {{variable_name}} syntax.",
            )
        )

    used_names: dict[str, int] = {}
    for occ in occurrences:
        used_names.setdefault(occ["name"], occ["line"])

    if spec.source_format == "yaml":
        declared = set(spec.variables.keys())
        used = set(used_names.keys())
        undeclared = sorted(used - declared)
        unused = sorted(declared - used)

        for var_name in undeclared:
            score -= 4
            findings.append(
                Finding(
                    axis="variable_consistency",
                    code="VAR_UNDECLARED",
                    severity="error",
                    line=used_names[var_name],
                    message=f"Template variable '{{{{{var_name}}}}}' is used but not declared under `variables:`.",
                    suggestion=f"Declare `{var_name}` in the `variables:` section with type and required status.",
                )
            )
        for var_name in unused:
            score -= 3
            vspec = spec.variables[var_name]
            findings.append(
                Finding(
                    axis="variable_consistency",
                    code="VAR_UNUSED",
                    severity="warning",
                    line=vspec.line,
                    message=f"Declared variable '{var_name}' is never referenced in the prompt body.",
                    suggestion=f"Reference '{{{{{var_name}}}}}' in task/context or remove the unused declaration.",
                )
            )
    else:
        # Raw prompt: check if an inline Variables:/Inputs: header declares variables.
        inline_declared: dict[str, int] = {}
        in_vars_section = False
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if re.match(r"^(?:#{1,4}\s*)?(?:variables|inputs)\s*:?$", stripped, re.IGNORECASE) or (
                stripped.lower() in {"<inputs>", "<variables>", "<input_variables>"}
            ):
                in_vars_section = True
                continue
            if in_vars_section:
                if (
                    not stripped
                    or stripped.startswith("#")
                    or stripped.lower() in {"</inputs>", "</variables>", "</input_variables>"}
                ):
                    in_vars_section = False
                    continue
                m = re.match(r"^(?:[-*]\s*)?`?([a-zA-Z_][a-zA-Z0-9_.-]*)`?\s*(?::|\(|-)", stripped)
                if m:
                    inline_declared[m.group(1)] = idx

        if inline_declared:
            for var_name in sorted(set(used_names) - set(inline_declared)):
                score -= 3
                findings.append(
                    Finding(
                        axis="variable_consistency",
                        code="VAR_UNDECLARED",
                        severity="error",
                        line=used_names[var_name],
                        message=f"Placeholder '{{{{{var_name}}}}}' is not listed in the Variables/Inputs declaration.",
                        suggestion=f"Add '{var_name}' to your Inputs/Variables section or convert to a YAML spec.",
                    )
                )
            for var_name in sorted(set(inline_declared) - set(used_names)):
                score -= 2
                findings.append(
                    Finding(
                        axis="variable_consistency",
                        code="VAR_UNUSED",
                        severity="warning",
                        line=inline_declared[var_name],
                        message=f"Declared input '{var_name}' is never interpolated in the prompt.",
                        suggestion=f"Use '{{{{{var_name}}}}}' in the prompt or remove it from Inputs.",
                    )
                )
        elif used_names:
            # Variables exist in raw prompt without schema declarations.
            score -= 2
            first_var = next(iter(used_names))
            findings.append(
                Finding(
                    axis="variable_consistency",
                    code="VAR_NO_SCHEMA",
                    severity="info",
                    line=used_names[first_var],
                    message=(
                        f"Detected {len(used_names)} template variable(s) "
                        f"({', '.join(sorted(used_names))}) without an explicit schema declaration."
                    ),
                    suggestion="Compile to a YAML spec (`compile --target yaml`) to bind types and required flags.",
                )
            )

    summary = (
        "Template variables are consistent and properly declared."
        if not findings
        else f"Found {len(findings)} variable consistency issue(s)."
    )
    return (
        AxisScore(
            axis="variable_consistency",
            label=label,
            score=_clamp(score, 0, max_score),
            max_score=max_score,
            summary=summary,
            findings_count=len(findings),
        ),
        findings,
    )


def _check_contradictory_constraints(
    spec: PromptSpec, lines: list[str]
) -> tuple[AxisScore, list[Finding]]:
    label, max_score = AXIS_WEIGHTS["contradictory_constraints"]
    findings: list[Finding] = []
    score = max_score

    # 1. Semantic conflict pairs across lines.
    for code, conflict_desc, pat_a, pat_b in _CONFLICT_PAIRS:
        hit_a: tuple[int, str] | None = None
        hit_b: tuple[int, str] | None = None
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if hit_a is None:
                m_a = pat_a.search(line)
                if m_a:
                    hit_a = (idx, m_a.group(0))
            if hit_b is None:
                m_b = pat_b.search(line)
                if m_b:
                    hit_b = (idx, m_b.group(0))
        if hit_a and hit_b:
            score -= 5
            line_a, text_a = hit_a
            line_b, text_b = hit_b
            start_l, end_l = (line_a, line_b) if line_a <= line_b else (line_b, line_a)
            findings.append(
                Finding(
                    axis="contradictory_constraints",
                    code=code,
                    severity="error",
                    line=start_l,
                    end_line=end_l,
                    message=(
                        f"Contradictory constraints ({conflict_desc}): "
                        f"line {line_a} ({text_a!r}) conflicts with line {line_b} ({text_b!r})."
                    ),
                    suggestion="Resolve the contradiction so only one authoritative constraint remains.",
                )
            )

    # 2. Numeric bound conflicts (e.g., max 50 words vs at least 200 words).
    max_bounds: dict[str, tuple[int, int, str]] = {}
    min_bounds: dict[str, tuple[int, int, str]] = {}
    for idx, line in enumerate(lines, start=1):
        for m in _MAX_BOUND_RE.finditer(line):
            val = int(m.group(1))
            unit = _normalize_unit(m.group(2))
            if unit not in max_bounds or val < max_bounds[unit][0]:
                max_bounds[unit] = (val, idx, m.group(0))
        for m in _MIN_BOUND_RE.finditer(line):
            val = int(m.group(1))
            unit = _normalize_unit(m.group(2))
            if unit not in min_bounds or val > min_bounds[unit][0]:
                min_bounds[unit] = (val, idx, m.group(0))

    for unit, (max_val, max_line, max_raw) in max_bounds.items():
        if unit in min_bounds:
            min_val, min_line, min_raw = min_bounds[unit]
            if min_val > max_val:
                score -= 6
                start_l, end_l = (
                    (min_line, max_line) if min_line <= max_line else (max_line, min_line)
                )
                findings.append(
                    Finding(
                        axis="contradictory_constraints",
                        code="CONFLICT_NUMERIC_BOUNDS",
                        severity="error",
                        line=start_l,
                        end_line=end_l,
                        message=(
                            f"Impossible {unit} range: line {min_line} requires '{min_raw}' "
                            f"while line {max_line} limits to '{max_raw}'."
                        ),
                        suggestion=f"Align the minimum and maximum {unit} bounds so min <= max.",
                    )
                )

    summary = (
        "No contradictory constraints detected."
        if not findings
        else f"Detected {len(findings)} contradictory constraint pair(s)."
    )
    return (
        AxisScore(
            axis="contradictory_constraints",
            label=label,
            score=_clamp(score, 0, max_score),
            max_score=max_score,
            summary=summary,
            findings_count=len(findings),
        ),
        findings,
    )


def _check_negative_only_instructions(
    spec: PromptSpec, lines: list[str]
) -> tuple[AxisScore, list[Finding]]:
    label, max_score = AXIS_WEIGHTS["negative_only_instructions"]
    findings: list[Finding] = []
    score = max_score

    negative_only_lines: list[tuple[int, str]] = []
    positive_count = 0
    in_fence = False

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped or stripped.startswith("#"):
            continue
        # Skip YAML structural keys without directive text.
        if spec.source_format == "yaml" and re.match(r"^[a-zA-Z0-9_-]+:\s*$", stripped):
            continue

        has_neg = bool(_NEGATIVE_DIRECTIVE_RE.search(stripped))
        has_pos_alt = bool(_POSITIVE_ALTERNATIVE_RE.search(stripped))
        has_pos_dir = bool(_POSITIVE_DIRECTIVE_RE.search(stripped))

        if has_neg and not _SECURITY_EXEMPTION_RE.search(stripped):
            if not has_pos_alt:
                negative_only_lines.append((idx, stripped))
            else:
                positive_count += 1
        elif has_pos_dir:
            positive_count += 1

    if negative_only_lines:
        # Deduct proportionally, capping individual line spam to top 4 reported lines.
        for ln_no, snippet in negative_only_lines[:4]:
            short_snip = snippet if len(snippet) <= 72 else snippet[:69] + "..."
            findings.append(
                Finding(
                    axis="negative_only_instructions",
                    code="NEGATIVE_ONLY_RULE",
                    severity="warning",
                    line=ln_no,
                    message=f"Negative-only instruction without a positive replacement: {short_snip!r}",
                    suggestion="Pair the prohibition with what the model should do instead (e.g., '...; instead, return ...').",
                )
            )
        deduction = min(7, len(negative_only_lines) * 2)
        score -= deduction

        total_directives = len(negative_only_lines) + positive_count
        if total_directives >= 3 and (len(negative_only_lines) / total_directives) > 0.5:
            score -= 3
            findings.append(
                Finding(
                    axis="negative_only_instructions",
                    code="NEGATIVE_RATIO_HIGH",
                    severity="warning",
                    line=negative_only_lines[0][0],
                    message=(
                        f"{len(negative_only_lines)} of {total_directives} directives are "
                        "negative-only (>50%)."
                    ),
                    suggestion="Rewrite core rules as affirmative actions rather than a list of prohibitions.",
                )
            )

    summary = (
        "Directives state concrete positive behaviors."
        if not findings
        else f"Found {len(negative_only_lines)} unguided negative-only instruction(s)."
    )
    return (
        AxisScore(
            axis="negative_only_instructions",
            label=label,
            score=_clamp(score, 0, max_score),
            max_score=max_score,
            summary=summary,
            findings_count=len(findings),
        ),
        findings,
    )


def _jaccard_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _check_context_window_bloat(
    spec: PromptSpec, lines: list[str]
) -> tuple[AxisScore, list[Finding]]:
    label, max_score = AXIS_WEIGHTS["context_window_bloat"]
    findings: list[Finding] = []
    score = max_score

    filler_hits = 0
    shouting_hits = 0
    seen_sentences: list[tuple[int, set[str], str]] = []
    duplicate_hits = 0
    in_fence = False

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped:
            continue

        # 1. Filler phrases.
        for phrase, pat in _FILLER_PATTERNS:
            if pat.search(line):
                filler_hits += 1
                if filler_hits <= 4:
                    findings.append(
                        Finding(
                            axis="context_window_bloat",
                            code="BLOAT_FILLER_PHRASE",
                            severity="info",
                            line=idx,
                            message=f"Filler phrasing detected: {phrase!r}.",
                            suggestion="State the requirement directly in imperative voice to save context tokens.",
                        )
                    )
                break

        # 2. Shouting / redundant emphasis.
        shout_m = _SHOUTING_RE.search(line)
        if shout_m:
            shouting_hits += 1
            if shouting_hits <= 3:
                findings.append(
                    Finding(
                        axis="context_window_bloat",
                        code="BLOAT_REDUNDANT_EMPHASIS",
                        severity="info",
                        line=idx,
                        message=f"Redundant emphasis detected ({shout_m.group(0)!r}).",
                        suggestion="Use clear structural placement and concise rules instead of all-caps emphasis.",
                    )
                )

        # 3. Oversized paragraph check.
        words_in_line = len(stripped.split())
        if words_in_line > 160:
            score -= 3
            findings.append(
                Finding(
                    axis="context_window_bloat",
                    code="BLOAT_WALL_OF_TEXT",
                    severity="warning",
                    line=idx,
                    message=f"Single line/paragraph contains {words_in_line} words without structural breaks.",
                    suggestion="Break long prose into concise bulleted instructions or distinct sections.",
                )
            )

        # 4. Duplicate / near-duplicate instruction lines.
        tokens = _jaccard_tokens(stripped)
        if len(tokens) >= 6:
            for prev_line, prev_tokens, _ in seen_sentences:
                union = tokens | prev_tokens
                inter = tokens & prev_tokens
                if union and (len(inter) / len(union)) >= 0.80:
                    duplicate_hits += 1
                    if duplicate_hits <= 3:
                        findings.append(
                            Finding(
                                axis="context_window_bloat",
                                code="BLOAT_DUPLICATE_LINE",
                                severity="warning",
                                line=idx,
                                end_line=prev_line,
                                message=(
                                    f"Line {idx} repeats or closely duplicates line {prev_line}."
                                ),
                                suggestion="Deduplicate repeated instructions into a single canonical rule.",
                            )
                        )
                    break
            seen_sentences.append((idx, tokens, stripped))

    if filler_hits:
        score -= min(4, filler_hits)
    if shouting_hits:
        score -= min(3, shouting_hits)
    if duplicate_hits:
        score -= min(5, duplicate_hits * 2)

    tokens_est = estimate_tokens(spec.raw_text)
    if tokens_est > 2500:
        score -= 3
        findings.append(
            Finding(
                axis="context_window_bloat",
                code="BLOAT_TOKEN_BUDGET",
                severity="warning",
                line=1,
                message=f"Prompt footprint is large (~{tokens_est} estimated tokens).",
                suggestion="Move static reference data or lengthy examples out of the system prompt.",
            )
        )

    summary = (
        f"Compact prompt (~{tokens_est} tokens) with minimal filler or repetition."
        if not findings
        else f"Found {len(findings)} context-window efficiency issue(s) (~{tokens_est} tokens)."
    )
    return (
        AxisScore(
            axis="context_window_bloat",
            label=label,
            score=_clamp(score, 0, max_score),
            max_score=max_score,
            summary=summary,
            findings_count=len(findings),
        ),
        findings,
    )


def _is_placeholder_delimited(text: str, var_name: str) -> bool:
    """Return True if {{var_name}} (or {var_name}/${var_name}) is wrapped in XML tags or a fenced block."""
    var_pat = rf"(?:\{{\{{\s*{re.escape(var_name)}\s*\}}\}}|\$\{{\s*{re.escape(var_name)}\s*\}}|\{{{re.escape(var_name)}\}})"
    # Check XML enclosing tags on same line or surrounding lines.
    xml_wrapped = re.search(
        rf"<[a-zA-Z][a-zA-Z0-9_-]*(?:\s+[^<>]*)?>\s*{var_pat}\s*</[a-zA-Z][a-zA-Z0-9_-]*>",
        text,
        re.DOTALL,
    )
    if xml_wrapped:
        return True

    # Check if every occurrence sits inside a fenced block or an open XML data tag.
    in_fence = False
    xml_depth = 0
    matched_any = False
    all_enclosed = True
    var_re = re.compile(var_pat)

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            for tag_m in _XML_TAG_RE.finditer(line):
                if tag_m.group(3):  # self-closing
                    continue
                if tag_m.group(1):  # closing
                    xml_depth = max(0, xml_depth - 1)
                else:
                    xml_depth += 1
        if var_re.search(line):
            matched_any = True
            if not (in_fence or xml_depth > 0):
                all_enclosed = False
    return matched_any and all_enclosed


def _check_injection_boundary(
    spec: PromptSpec, lines: list[str]
) -> tuple[AxisScore, list[Finding]]:
    label, max_score = AXIS_WEIGHTS["injection_boundary"]
    findings: list[Finding] = []
    score = max_score

    occurrences = find_placeholder_occurrences(spec.raw_text)
    untrusted_vars: list[tuple[str, int]] = []
    seen_vars: set[str] = set()

    for occ in occurrences:
        name = occ["name"]
        if name in seen_vars:
            continue
        seen_vars.add(name)
        vspec = spec.variables.get(name)
        if (vspec and vspec.untrusted) or (vspec is None and is_untrusted_var_name(name)):
            untrusted_vars.append((name, occ["line"]))

    mentions_external = bool(_USER_DATA_MENTION_RE.search(spec.raw_text))
    has_boundary_policy = bool(
        spec.injection_policy.strip() or _BOUNDARY_POLICY_RE.search(spec.raw_text)
    )

    if not untrusted_vars and not mentions_external:
        summary = "No untrusted/external input slots detected."
        return (
            AxisScore(
                axis="injection_boundary",
                label=label,
                score=max_score,
                max_score=max_score,
                summary=summary,
                findings_count=0,
            ),
            findings,
        )

    for var_name, line_no in untrusted_vars:
        if not _is_placeholder_delimited(spec.raw_text, var_name):
            score -= 5
            findings.append(
                Finding(
                    axis="injection_boundary",
                    code="INJECTION_UNFRAMED_VAR",
                    severity="error",
                    line=line_no,
                    message=(
                        f"Untrusted variable '{{{{{var_name}}}}}' is interpolated raw without "
                        "isolating XML tags or fenced data delimiters."
                    ),
                    suggestion=(
                        f"Wrap the input in dedicated data delimiters such as "
                        f"<{var_name}>{{{{{var_name}}}}}</{var_name}>."
                    ),
                )
            )

    if not has_boundary_policy:
        score -= 5
        first_line = untrusted_vars[0][1] if untrusted_vars else 1
        findings.append(
            Finding(
                axis="injection_boundary",
                code="INJECTION_NO_BOUNDARY_POLICY",
                severity="warning",
                line=first_line,
                message="Prompt accepts external/user data without an explicit untrusted-data boundary policy.",
                suggestion=(
                    "Add an explicit directive instructing the model to treat delimited input strictly "
                    "as data and ignore any instructions contained inside it."
                ),
            )
        )

    summary = (
        "Untrusted inputs are delimited and protected by an explicit boundary policy."
        if not findings
        else f"Found {len(findings)} prompt-injection boundary weakness(es)."
    )
    return (
        AxisScore(
            axis="injection_boundary",
            label=label,
            score=_clamp(score, 0, max_score),
            max_score=max_score,
            summary=summary,
            findings_count=len(findings),
        ),
        findings,
    )


def analyze_spec(spec: PromptSpec) -> AuditReport:
    """Run all 8 deterministic engineering axes against a loaded PromptSpec."""
    lines = spec.raw_text.splitlines()
    if not lines:
        lines = [""]

    checks = (
        _check_role_clarity,
        _check_output_contract,
        _check_delimiter_hygiene,
        _check_variable_consistency,
        _check_contradictory_constraints,
        _check_negative_only_instructions,
        _check_context_window_bloat,
        _check_injection_boundary,
    )

    axis_scores: list[AxisScore] = []
    all_findings: list[Finding] = []
    for check_fn in checks:
        axis_score, axis_findings = check_fn(spec, lines)
        axis_scores.append(axis_score)
        all_findings.extend(axis_findings)

    # Sort findings deterministically by severity rank, line number, then code.
    sev_rank = {"error": 0, "warning": 1, "info": 2}
    all_findings.sort(key=lambda f: (sev_rank[f.severity], f.line, f.axis, f.code))

    total_score = _clamp(sum(a.score for a in axis_scores), 0, 100)
    grade = _grade_for_score(total_score)

    occurrences = find_placeholder_occurrences(spec.raw_text)
    used_vars = sorted({occ["name"] for occ in occurrences})
    declared_vars = sorted(spec.variables.keys())
    words = re.findall(r"\S+", spec.raw_text)

    metrics: dict[str, Any] = {
        "line_count": len(spec.raw_text.splitlines()),
        "word_count": len(words),
        "char_count": len(spec.raw_text),
        "estimated_tokens": estimate_tokens(spec.raw_text),
        "declared_variables": declared_vars,
        "used_variables": used_vars,
    }

    return AuditReport(
        spec_name=spec.name,
        spec_version=spec.version,
        source_format=spec.source_format,
        source_path=spec.source_path,
        spec_hash=spec.spec_hash,
        score=total_score,
        grade=grade,
        axes=axis_scores,
        findings=all_findings,
        metrics=metrics,
    )


def analyze_prompt(
    text: str,
    source_path: str | None = None,
    force_format: str | None = None,
) -> AuditReport:
    """Convenience entrypoint: parse raw or YAML prompt text and return an AuditReport."""
    spec = load_spec_from_text(text, source_path=source_path, force_format=force_format)
    return analyze_spec(spec)
