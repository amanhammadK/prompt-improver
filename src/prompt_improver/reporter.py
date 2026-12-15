"""Prompt card formatting for table, JSON, and Markdown audit exports."""

from __future__ import annotations

import json

from prompt_improver.models import AuditFormat, AuditReport

_SEV_LABELS = {
    "error": "ERROR",
    "warning": "WARN",
    "info": "INFO",
}


def _bar(score: int, max_score: int, width: int = 10) -> str:
    if max_score <= 0:
        return "[" + ("." * width) + "]"
    filled = int(round((score / max_score) * width))
    filled = max(0, min(width, filled))
    return "[" + ("#" * filled) + ("." * (width - filled)) + "]"


def _format_line_ref(line: int, end_line: int | None) -> str:
    if end_line is not None and end_line != line:
        return f"L{line}-L{end_line}"
    return f"L{line}"


def format_audit_table(report: AuditReport) -> str:
    """Render a deterministic ASCII Prompt Card and findings table."""
    lines: list[str] = []
    source = report.source_path or "<stdin>"
    metrics = report.metrics

    header = f"PROMPT CARD: {report.spec_name} (v{report.spec_version})"
    rule = "=" * max(74, len(header))
    lines.append(rule)
    lines.append(header)
    lines.append(rule)
    lines.append(
        f"Score: {report.score}/100 (Grade {report.grade})  |  "
        f"Format: {report.source_format}  |  Hash: {report.spec_hash}"
    )
    lines.append(
        f"Source: {source}  |  Lines: {metrics.get('line_count', 0)}  |  "
        f"Est. Tokens: {metrics.get('estimated_tokens', 0)}"
    )
    used_vars = metrics.get("used_variables") or []
    declared_vars = metrics.get("declared_variables") or []
    var_summary = ", ".join(sorted(set(used_vars) | set(declared_vars))) or "(none)"
    lines.append(f"Variables: {var_summary}")
    lines.append(
        f"Findings: {report.error_count} error(s), "
        f"{report.warning_count} warning(s), {report.info_count} info"
    )
    lines.append("")

    # Axis table
    axis_col = 26
    score_col = 8
    bar_col = 12
    lines.append(f"{'Axis':<{axis_col}} {'Score':>{score_col}}  {'Meter':<{bar_col}}  Summary")
    lines.append("-" * 74)
    for axis in report.axes:
        score_str = f"{axis.score}/{axis.max_score}"
        meter = _bar(axis.score, axis.max_score, width=10)
        lines.append(
            f"{axis.label:<{axis_col}} {score_str:>{score_col}}  {meter:<{bar_col}}  {axis.summary}"
        )

    lines.append("")
    if not report.findings:
        lines.append("Findings: none (all 8 axes passed without issues).")
    else:
        lines.append("Findings:")
        lines.append("-" * 74)
        for f in report.findings:
            sev = _SEV_LABELS.get(f.severity, f.severity.upper())
            loc = _format_line_ref(f.line, f.end_line)
            lines.append(f"[{sev:<5}] {loc:<9} {f.code} ({f.axis})")
            lines.append(f"        {f.message}")
            if f.suggestion:
                lines.append(f"        Fix: {f.suggestion}")
    return "\n".join(lines) + "\n"


def format_audit_json(report: AuditReport) -> str:
    """Render the prompt card as formatted JSON."""
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"


def format_audit_markdown(report: AuditReport) -> str:
    """Render the prompt card as a portable Markdown report."""
    metrics = report.metrics
    used_vars = metrics.get("used_variables") or []
    declared_vars = metrics.get("declared_variables") or []
    var_summary = ", ".join(f"`{v}`" for v in sorted(set(used_vars) | set(declared_vars))) or "none"

    lines: list[str] = [
        f"# Prompt Card: {report.spec_name} (v{report.spec_version})",
        "",
        f"- **Score:** {report.score}/100 (Grade {report.grade})",
        f"- **Source:** `{report.source_path or '<stdin>'}` ({report.source_format})",
        f"- **Spec Hash:** `{report.spec_hash}`",
        f"- **Size:** {metrics.get('line_count', 0)} lines, ~{metrics.get('estimated_tokens', 0)} tokens",
        f"- **Variables:** {var_summary}",
        f"- **Findings:** {report.error_count} errors, {report.warning_count} warnings, {report.info_count} info",
        "",
        "## Axis Breakdown",
        "",
        "| Axis | Score | Findings | Summary |",
        "| --- | ---: | ---: | --- |",
    ]
    for axis in report.axes:
        lines.append(
            f"| {axis.label} | {axis.score}/{axis.max_score} | {axis.findings_count} | {axis.summary} |"
        )

    lines.append("")
    lines.append("## Findings")
    lines.append("")
    if not report.findings:
        lines.append("No findings reported.")
    else:
        for f in report.findings:
            sev = _SEV_LABELS.get(f.severity, f.severity.upper())
            loc = _format_line_ref(f.line, f.end_line)
            lines.append(f"- **[{sev}]** `{loc}` `{f.code}` ({f.axis}): {f.message}")
            if f.suggestion:
                lines.append(f"  - Suggestion: {f.suggestion}")
    return "\n".join(lines) + "\n"


def format_audit_report(report: AuditReport, fmt: AuditFormat = "table") -> str:
    """Export an AuditReport in table, json, or markdown format."""
    if fmt == "table":
        return format_audit_table(report)
    if fmt == "json":
        return format_audit_json(report)
    if fmt == "markdown":
        return format_audit_markdown(report)
    raise ValueError(f"Unsupported audit format: {fmt!r}")
