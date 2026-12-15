"""Tests for the stdlib YAML subset parser and serializer."""

from __future__ import annotations

import pytest

from prompt_improver.yaml_parser import (
    YAMLParseError,
    dumps_yaml,
    loads_yaml,
    loads_yaml_with_lines,
)


def test_parse_nested_mapping_lists_and_block_scalars() -> None:
    yaml_text = """\
# Prompt spec comment
name: triage-spec
version: "1.2.0"
enabled: true
max_items: 5
threshold: 0.75
nullable: null
tags: [ops, triage, "high:priority"]
role: |-
  You are a senior reliability engineer.
  Analyze incoming incidents.
task: >-
  Summarize the outage report
  for service {{service_name}}.
instructions:
  - Identify root cause.
  - Extract affected hosts.
examples:
  - input: "DB timeout"
    output: '{"severity": "P1"}'
"""
    data, line_map = loads_yaml_with_lines(yaml_text)
    assert data["name"] == "triage-spec"
    assert data["version"] == "1.2.0"
    assert data["enabled"] is True
    assert data["max_items"] == 5
    assert data["threshold"] == 0.75
    assert data["nullable"] is None
    assert data["tags"] == ["ops", "triage", "high:priority"]
    assert data["role"] == "You are a senior reliability engineer.\nAnalyze incoming incidents."
    assert data["task"] == "Summarize the outage report for service {{service_name}}."
    assert data["instructions"] == ["Identify root cause.", "Extract affected hosts."]
    assert data["examples"] == [{"input": "DB timeout", "output": '{"severity": "P1"}'}]
    assert line_map["name"] == 2
    assert line_map["role"] == 9


def test_roundtrip_dumps_and_loads_yaml() -> None:
    original = {
        "name": "code-review",
        "version": "1.0.0",
        "role": "Senior Python reviewer\nFocus on correctness.",
        "variables": {
            "diff": {"type": "string", "required": True, "untrusted": True},
            "strict": {"type": "boolean", "required": False, "default": False},
        },
        "constraints": ["Return JSON only.", "Limit findings to 10 items."],
    }
    serialized = dumps_yaml(original)
    reloaded = loads_yaml(serialized)
    assert reloaded == original


def test_malformed_yaml_raises_with_line_number() -> None:
    bad_tabs = "name: test\n\tversion: 1.0\n"
    with pytest.raises(YAMLParseError) as exc_info:
        loads_yaml(bad_tabs)
    assert exc_info.value.line == 2

    bad_quote = 'name: "unterminated\nversion: 1.0\n'
    with pytest.raises(YAMLParseError) as exc_info2:
        loads_yaml(bad_quote)
    assert exc_info2.value.line == 1

    bad_indent = "name: test\n  stray: value\n"
    with pytest.raises(YAMLParseError) as exc_info3:
        loads_yaml(bad_indent)
    assert exc_info3.value.line == 2
