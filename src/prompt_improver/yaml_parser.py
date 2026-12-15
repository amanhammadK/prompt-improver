"""Minimal, dependency-free YAML subset parser and serializer with line tracking.

Supports the YAML features used in prompt specifications:
- Key-value mappings and nested mappings
- Sequences (lists of scalars or mappings)
- Block scalars (|, |-, |+, >, >-, >+)
- Inline flow lists ([a, b]) and flow mappings ({a: 1, b: 2})
- Single- and double-quoted strings, booleans, numbers, null
- Full-line and inline comments (# ...)
"""

from __future__ import annotations

import json
import re
from typing import Any


class YAMLParseError(ValueError):
    """Raised when a YAML prompt specification cannot be parsed."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.line = line
        prefix = f"YAML parse error at line {line}: " if line is not None else "YAML parse error: "
        super().__init__(f"{prefix}{message}")


_BLOCK_SCALAR_RE = re.compile(r"^([|>])([-+])?(\d+)?$")
_INT_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_FLOAT_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)\.[0-9]+(?:[eE][+-]?[0-9]+)?$")


def _strip_comment(text: str) -> str:
    """Remove an unquoted inline comment from a YAML value line."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif (
            ch == "#" and not in_single and not in_double and (idx == 0 or text[idx - 1].isspace())
        ):
            return text[:idx].rstrip()
    return text.rstrip()


def _split_key_value(content: str, line_no: int) -> tuple[str, str]:
    """Split a 'key: value' mapping entry respecting quoted keys."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(content):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            next_ch = content[idx + 1] if idx + 1 < len(content) else ""
            if next_ch == "" or next_ch.isspace():
                raw_key = content[:idx].strip()
                raw_val = content[idx + 1 :].strip()
                if not raw_key:
                    raise YAMLParseError("Empty mapping key", line_no)
                key = str(_parse_scalar(raw_key, line_no))
                return key, raw_val
    raise YAMLParseError(f"Expected 'key: value' mapping entry, got {content!r}", line_no)


def _has_mapping_colon(content: str) -> bool:
    """Return True if content contains an unquoted mapping colon."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(content):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            next_ch = content[idx + 1] if idx + 1 < len(content) else ""
            if next_ch == "" or next_ch.isspace():
                return idx > 0
    return False


def _split_flow_items(inner: str, line_no: int) -> list[str]:
    """Split comma-separated items in a flow list or flow mapping."""
    items: list[str] = []
    current: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            current.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            current.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            current.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            current.append(ch)
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
                current.append(ch)
            elif ch in "]}":
                depth -= 1
                if depth < 0:
                    raise YAMLParseError("Unmatched closing bracket in flow collection", line_no)
                current.append(ch)
            elif ch == "," and depth == 0:
                items.append("".join(current).strip())
                current = []
            else:
                current.append(ch)
        else:
            current.append(ch)
    if depth != 0 or in_single or in_double:
        raise YAMLParseError("Unterminated flow collection or quote", line_no)
    tail = "".join(current).strip()
    if tail:
        items.append(tail)
    return items


def _parse_scalar(raw: str, line_no: int) -> Any:
    """Parse a single YAML scalar or inline flow collection."""
    val = _strip_comment(raw).strip()
    if not val:
        return ""
    if val.startswith("["):
        if not val.endswith("]"):
            raise YAMLParseError("Unterminated inline list", line_no)
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item, line_no) for item in _split_flow_items(inner, line_no)]
    if val.startswith("{"):
        if not val.endswith("}"):
            raise YAMLParseError("Unterminated inline mapping", line_no)
        inner = val[1:-1].strip()
        if not inner:
            return {}
        result: dict[str, Any] = {}
        for item in _split_flow_items(inner, line_no):
            k, v = _split_key_value(item, line_no)
            result[k] = _parse_scalar(v, line_no)
        return result
    if val.startswith('"'):
        if not val.endswith('"') or len(val) < 2:
            raise YAMLParseError("Unterminated double-quoted string", line_no)
        try:
            return json.loads(val)
        except json.JSONDecodeError as exc:
            raise YAMLParseError(f"Invalid double-quoted string: {exc}", line_no) from exc
    if val.startswith("'"):
        if not val.endswith("'") or len(val) < 2:
            raise YAMLParseError("Unterminated single-quoted string", line_no)
        return val[1:-1].replace("''", "'")

    lower = val.lower()
    if lower in {"null", "~"}:
        return None
    if lower == "true":
        return True
    if lower == "false":
        return False
    if _INT_RE.match(val):
        return int(val)
    if _FLOAT_RE.match(val):
        return float(val)
    return val


class _Parser:
    """Recursive-descent indentation parser for YAML subset."""

    def __init__(self, text: str) -> None:
        self.lines: list[tuple[int, str]] = [
            (idx + 1, line.rstrip("\r")) for idx, line in enumerate(text.splitlines())
        ]
        self.pos = 0
        self.line_map: dict[str, int] = {}

    def _skip_empty(self) -> None:
        while self.pos < len(self.lines):
            _, raw = self.lines[self.pos]
            stripped = raw.strip()
            if not stripped or stripped.startswith("#") or stripped in {"---", "..."}:
                self.pos += 1
            else:
                break

    def _peek(self) -> tuple[int, int, str] | None:
        self._skip_empty()
        if self.pos >= len(self.lines):
            return None
        line_no, raw = self.lines[self.pos]
        if "\t" in raw[: len(raw) - len(raw.lstrip(" \t"))]:
            raise YAMLParseError("Tabs are not allowed for YAML indentation", line_no)
        indent = len(raw) - len(raw.lstrip(" "))
        return line_no, indent, raw[indent:]

    def parse(self) -> Any:
        nxt = self._peek()
        if nxt is None:
            return {}
        _, indent, content = nxt
        if content.startswith("- ") or content == "-":
            return self._parse_list(indent, prefix="")
        return self._parse_mapping(indent, prefix="")

    def _parse_block_scalar(self, parent_indent: int, indicator: str, line_no: int) -> str:
        match = _BLOCK_SCALAR_RE.match(indicator.strip())
        if not match:
            raise YAMLParseError(f"Invalid block scalar header {indicator!r}", line_no)
        style, chomp = match.group(1), match.group(2) or ""
        collected: list[str] = []
        block_indent: int | None = None

        while self.pos < len(self.lines):
            _, raw = self.lines[self.pos]
            if not raw.strip():
                collected.append("")
                self.pos += 1
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            if indent <= parent_indent:
                break
            if block_indent is None:
                block_indent = indent
            if indent < block_indent:
                break
            collected.append(raw[block_indent:])
            self.pos += 1

        trailing_blanks = 0
        while collected and collected[-1] == "":
            collected.pop()
            trailing_blanks += 1

        if style == "|":
            body = "\n".join(collected)
        else:
            # Folded scalar: join adjacent non-empty lines with spaces, keep paragraph breaks.
            parts: list[str] = []
            for idx, line in enumerate(collected):
                if line == "":
                    parts.append("\n")
                elif idx > 0 and collected[idx - 1] != "" and not line.startswith(" "):
                    parts.append(" " + line)
                else:
                    if parts and parts[-1] != "\n":
                        parts.append("\n")
                    parts.append(line)
            body = "".join(parts)

        if chomp == "-":
            return body
        if chomp == "+":
            return body + "\n" * (trailing_blanks + (1 if body else 0))
        return (body + "\n") if body else ""

    def _parse_mapping(self, base_indent: int, prefix: str) -> dict[str, Any]:
        mapping: dict[str, Any] = {}
        while True:
            nxt = self._peek()
            if nxt is None:
                break
            line_no, indent, content = nxt
            if indent < base_indent:
                break
            if indent > base_indent:
                raise YAMLParseError(
                    f"Unexpected indentation (expected {base_indent}, got {indent})", line_no
                )
            if content.startswith("- ") or content == "-":
                break

            key, raw_val = _split_key_value(content, line_no)
            key_path = f"{prefix}.{key}" if prefix else key
            self.line_map.setdefault(key_path, line_no)
            self.pos += 1

            cleaned_val = _strip_comment(raw_val).strip()
            if cleaned_val and _BLOCK_SCALAR_RE.match(cleaned_val):
                mapping[key] = self._parse_block_scalar(base_indent, cleaned_val, line_no)
            elif cleaned_val:
                mapping[key] = _parse_scalar(cleaned_val, line_no)
            else:
                child = self._peek()
                if child is None or child[1] <= base_indent:
                    mapping[key] = None
                else:
                    _, child_indent, child_content = child
                    if child_content.startswith("- ") or child_content == "-":
                        mapping[key] = self._parse_list(child_indent, prefix=key_path)
                    else:
                        mapping[key] = self._parse_mapping(child_indent, prefix=key_path)
        return mapping

    def _parse_list(self, base_indent: int, prefix: str) -> list[Any]:
        items: list[Any] = []
        while True:
            nxt = self._peek()
            if nxt is None:
                break
            line_no, indent, content = nxt
            if indent < base_indent:
                break
            if indent > base_indent:
                raise YAMLParseError(
                    f"Unexpected list indentation (expected {base_indent}, got {indent})", line_no
                )
            if not (content.startswith("- ") or content == "-"):
                break

            self.pos += 1
            rest = content[2:].strip() if content.startswith("- ") else ""
            item_prefix = f"{prefix}[{len(items)}]"
            cleaned = _strip_comment(rest).strip()

            if not cleaned:
                child = self._peek()
                if child is None or child[1] <= base_indent:
                    items.append(None)
                else:
                    _, child_indent, child_content = child
                    if child_content.startswith("- ") or child_content == "-":
                        items.append(self._parse_list(child_indent, prefix=item_prefix))
                    else:
                        items.append(self._parse_mapping(child_indent, prefix=item_prefix))
            elif _BLOCK_SCALAR_RE.match(cleaned):
                items.append(self._parse_block_scalar(base_indent, cleaned, line_no))
            elif _has_mapping_colon(rest) and not (
                rest.startswith('"') or rest.startswith("'") or rest.startswith("{")
            ):
                # Inline first key of a mapping item inside a list: `- key: value`
                key, raw_val = _split_key_value(rest, line_no)
                item_map: dict[str, Any] = {}
                key_path = f"{item_prefix}.{key}"
                self.line_map.setdefault(key_path, line_no)
                val_clean = _strip_comment(raw_val).strip()
                item_indent = base_indent + 2
                if val_clean and _BLOCK_SCALAR_RE.match(val_clean):
                    item_map[key] = self._parse_block_scalar(item_indent, val_clean, line_no)
                elif val_clean:
                    item_map[key] = _parse_scalar(val_clean, line_no)
                else:
                    child = self._peek()
                    if child is None or child[1] <= item_indent:
                        item_map[key] = None
                    else:
                        _, c_indent, c_content = child
                        if c_content.startswith("- ") or c_content == "-":
                            item_map[key] = self._parse_list(c_indent, prefix=key_path)
                        else:
                            item_map[key] = self._parse_mapping(c_indent, prefix=key_path)
                # Parse subsequent keys belonging to this mapping item.
                while True:
                    sub = self._peek()
                    if sub is None or sub[1] < item_indent:
                        break
                    if sub[1] == item_indent and (sub[2].startswith("- ") or sub[2] == "-"):
                        break
                    more = self._parse_mapping(sub[1], prefix=item_prefix)
                    item_map.update(more)
                    break
                items.append(item_map)
            else:
                items.append(_parse_scalar(cleaned, line_no))
        return items


def loads_yaml_with_lines(text: str) -> tuple[Any, dict[str, int]]:
    """Parse YAML text and return (parsed_data, key_path -> 1-based line number)."""
    parser = _Parser(text)
    data = parser.parse()
    return data, parser.line_map


def loads_yaml(text: str) -> Any:
    """Parse YAML text into Python primitives (dict, list, str, int, float, bool, None)."""
    data, _ = loads_yaml_with_lines(text)
    return data


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if text == "":
        return '""'
    needs_quote = (
        text[0] in " -?:,[]{}#&*!|>'\"%@`"
        or text[-1].isspace()
        or ": " in text
        or " #" in text
        or text.lower() in {"true", "false", "null", "yes", "no", "~"}
        or _INT_RE.match(text) is not None
        or _FLOAT_RE.match(text) is not None
    )
    if needs_quote:
        return json.dumps(text, ensure_ascii=False)
    return text


def dumps_yaml(data: Any, indent: int = 0) -> str:
    """Serialize Python primitives into deterministic, readable YAML."""
    pad = " " * indent
    if isinstance(data, dict):
        if not data:
            return f"{pad}{{}}"
        lines: list[str] = []
        for key, value in data.items():
            key_str = _format_scalar(str(key)) if ":" in str(key) or " " in str(key) else str(key)
            if isinstance(value, str) and "\n" in value:
                lines.append(f"{pad}{key_str}: |-")
                for subline in value.splitlines():
                    lines.append(f"{pad}  {subline}" if subline else "")
            elif isinstance(value, (dict, list)) and value:
                lines.append(f"{pad}{key_str}:")
                lines.append(dumps_yaml(value, indent + 2))
            elif isinstance(value, dict):
                lines.append(f"{pad}{key_str}: {{}}")
            elif isinstance(value, list):
                lines.append(f"{pad}{key_str}: []")
            else:
                lines.append(f"{pad}{key_str}: {_format_scalar(value)}")
        return "\n".join(lines)
    if isinstance(data, list):
        if not data:
            return f"{pad}[]"
        lines = []
        for item in data:
            if isinstance(item, dict) and item:
                first = True
                for k, v in item.items():
                    prefix = f"{pad}- " if first else f"{pad}  "
                    first = False
                    if isinstance(v, str) and "\n" in v:
                        lines.append(f"{prefix}{k}: |-")
                        for subline in v.splitlines():
                            lines.append(f"{pad}    {subline}" if subline else "")
                    elif isinstance(v, (dict, list)) and v:
                        lines.append(f"{prefix}{k}:")
                        lines.append(dumps_yaml(v, indent + 4))
                    else:
                        lines.append(f"{prefix}{k}: {_format_scalar(v)}")
            elif isinstance(item, str) and "\n" in item:
                lines.append(f"{pad}- |-")
                for subline in item.splitlines():
                    lines.append(f"{pad}  {subline}" if subline else "")
            else:
                lines.append(f"{pad}- {_format_scalar(item)}")
        return "\n".join(lines)
    return f"{pad}{_format_scalar(data)}"
