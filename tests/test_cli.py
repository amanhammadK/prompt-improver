"""End-to-end CLI tests covering subcommands, formats, and exit codes."""

from __future__ import annotations

import json
from pathlib import Path

from prompt_improver.cli import main


def test_cli_init_audit_compile_and_render_workflow(tmp_path: Path, capsys) -> None:
    spec_path = tmp_path / "triage.yaml"
    rc_init = main(["init", str(spec_path), "--name", "ticket-triage"])
    assert rc_init == 0
    assert spec_path.is_file()
    capsys.readouterr()

    # Audit in table format with passing gate
    rc_audit = main(
        ["audit", str(spec_path), "--format", "table", "--min-score", "85", "--fail-on-error"]
    )
    assert rc_audit == 0
    table_out = capsys.readouterr().out
    assert "PROMPT CARD: ticket-triage (v1.0.0)" in table_out
    assert "Role Clarity" in table_out
    assert "Injection Boundary" in table_out

    # Audit in JSON format
    rc_json = main(["audit", str(spec_path), "--format", "json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["prompt_card"]["name"] == "ticket-triage"
    assert payload["prompt_card"]["score"] >= 85
    assert len(payload["axes"]) == 8

    # Audit in Markdown format
    rc_md = main(["audit", str(spec_path), "--format", "markdown"])
    assert rc_md == 0
    md_out = capsys.readouterr().out
    assert "# Prompt Card: ticket-triage (v1.0.0)" in md_out
    assert "| Axis | Score | Findings | Summary |" in md_out

    # Compile to XML output file
    compiled_path = tmp_path / "triage.xml"
    rc_comp = main(["compile", str(spec_path), "--target", "xml", "-o", str(compiled_path)])
    assert rc_comp == 0
    assert '<prompt_spec name="ticket-triage" version="1.0.0">' in compiled_path.read_text(
        encoding="utf-8"
    )

    # Render using JSON file + inline override
    vars_path = tmp_path / "vars.json"
    vars_path.write_text(
        json.dumps({"component": "api", "bug_report": "502 Bad Gateway on /v2/search"}),
        encoding="utf-8",
    )
    rc_render = main(["render", str(spec_path), "--vars", str(vars_path), "--strict"])
    assert rc_render == 0
    rendered_out = capsys.readouterr().out
    assert "502 Bad Gateway on /v2/search" in rendered_out
    assert "<bug_report>502 Bad Gateway on /v2/search</bug_report>" in rendered_out


def test_cli_exit_codes_for_gates_and_errors(tmp_path: Path, capsys) -> None:
    weak_prompt = tmp_path / "weak.txt"
    weak_prompt.write_text(
        "Answer {{user_input}} briefly. Also write an exhaustive essay.\n",
        encoding="utf-8",
    )

    # Fails --min-score and --fail-on-error with exit code 1
    rc_fail = main(["audit", str(weak_prompt), "--min-score", "90", "--fail-on-error"])
    assert rc_fail == 1
    capsys.readouterr()

    # Render missing required variable returns exit code 1
    rc_missing = main(["render", str(weak_prompt), "--format", "json"])
    assert rc_missing == 1
    render_json = json.loads(capsys.readouterr().out)
    assert render_json["valid"] is False
    assert "user_input" in render_json["missing_variables"]

    # Missing file returns exit code 2
    rc_not_found = main(["audit", str(tmp_path / "does-not-exist.yaml")])
    assert rc_not_found == 2
    assert "not found" in capsys.readouterr().err.lower()

    # Malformed JSON payload returns exit code 2
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    rc_bad_json = main(["render", str(weak_prompt), "--vars", str(bad_json)])
    assert rc_bad_json == 2
    assert "malformed json" in capsys.readouterr().err.lower()


def test_cli_init_refuses_overwrite_without_force(tmp_path: Path, capsys) -> None:
    out_file = tmp_path / "existing.yaml"
    out_file.write_text("name: existing\n", encoding="utf-8")
    assert main(["init", str(out_file)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert main(["init", str(out_file), "--force"]) == 0
    capsys.readouterr()
