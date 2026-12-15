# prompt-improver

Deterministic structural linter and template compiler that turns loose prompts into versioned, schema-bound prompt specs.

`prompt-improver` runs completely offline with Python 3.10+ standard library modules only (zero runtime dependencies, no LLM API keys required). It evaluates raw prompts or YAML prompt specs across 8 engineering axes, emits line-referenced findings with a 0-100 score, compiles specs into clean XML-delimited or Markdown-sectioned prompts, validates template variables against JSON payloads, and exports portable prompt cards.

## Architecture and Dataflow

```text
  raw prompt (.txt/.md)  --+
                           |--> [ spec loader & parser ] --> PromptSpec (AST + line map)
  YAML spec (.yaml/.yml) --+                                        |
                                    +-------------------------------+-------------------------------+
                                    |                               |                               |
                                    v                               v                               v
                         [ 8-axis analyzer ]                 [ compiler ]                    [ renderer ]
                         - role clarity (12)                 - --target xml                  - type / enum / regex
                         - output contract (15)              - --target markdown             - required / defaults
                         - delimiter hygiene (12)            - --target yaml                 - strict key checks
                         - variable consistency (13)         - placeholder normalization     - delimiter breakout
                         - contradictory constraints (13)    - untrusted input framing         escaping
                         - negative-only rules (10)                 |                               |
                         - context-window bloat (12)                v                               v
                         - injection boundary (13)           structured prompt              validated prompt
                                    |                        or versioned YAML              or JSON report
                                    v
                         [ prompt card exporter ]
                         - --format table | json | markdown
```

## Installation

Install directly from GitHub (requires Python 3.10+):

```bash
pip install git+https://github.com/amanhammadK/prompt-improver.git
```

Verify the CLI is available:

```bash
prompt-improver --help
```

## Quick Start

### 1. Audit a loose prompt

```bash
prompt-improver audit prompt.txt --format table
```

Sample output:

```text
==========================================================================
PROMPT CARD: prompt (v1.0.0)
==========================================================================
Score: 46/100 (Grade F)  |  Format: raw  |  Hash: 9a4f1c2e7b08d513
Source: prompt.txt  |  Lines: 7  |  Est. Tokens: 89
Variables: document, user_query
Findings: 4 error(s), 4 warning(s), 2 info

Axis                          Score  Meter         Summary
--------------------------------------------------------------------------
Role Clarity                   6/12  [#####.....]  Role present but lacks domain specificity or upfront placement.
Output Contract                2/15  [#.........]  No output contract specified.
Delimiter Hygiene              7/12  [######....]  Found 1 delimiter hygiene issue(s).
Variable Consistency           7/13  [#####.....]  Found 2 variable consistency issue(s).
Contradictory Constraints      8/13  [######....]  Detected 1 contradictory constraint pair(s).
Negative-Only Instructions     6/10  [######....]  Found 2 unguided negative-only instruction(s).
Context-Window Bloat           7/12  [######....]  Found 2 context-window efficiency issue(s) (~89 tokens).
Injection Boundary             3/13  [##........]  Found 2 prompt-injection boundary weakness(es).

Findings:
--------------------------------------------------------------------------
[ERROR] L2        INJECTION_UNFRAMED_VAR (injection_boundary)
        Untrusted variable '{{user_query}}' is interpolated raw without isolating XML tags or fenced data delimiters.
        Fix: Wrap the input in dedicated data delimiters such as <user_query>{{user_query}}</user_query>.
[ERROR] L3-L6     CONFLICT_LENGTH_STYLE (contradictory_constraints)
        Contradictory constraints (brevity vs. exhaustiveness): line 3 ('Be concise') conflicts with line 6 ('exhaustive').
        Fix: Resolve the contradiction so only one authoritative constraint remains.
```

Export machine-readable prompt cards or enforce CI quality gates:

```bash
prompt-improver audit specs/triage.yaml --format json --min-score 85 --fail-on-error
```

### 2. Compile a prompt into XML, Markdown, or versioned YAML

```bash
# Compile a loose prompt or YAML spec into an XML-delimited prompt
prompt-improver compile specs/triage.yaml --target xml

# Compile into Markdown sections
prompt-improver compile specs/triage.yaml --target markdown

# Migrate a loose raw prompt into a versioned YAML spec
prompt-improver compile raw_prompt.txt --target yaml --name ticket-triage --version 1.0.0 -o triage.yaml
```

### 3. Validate variables and render against a JSON payload

```bash
prompt-improver render specs/triage.yaml --vars payload.json --strict --escape-delimiters
```

You can also pass inline variable overrides or inspect validation details as JSON:

```bash
prompt-improver render specs/triage.yaml \
  --var component=billing \
  --var bug_report="Checkout returns HTTP 500 on empty coupon code." \
  --format json
```

### 4. Scaffold a starter YAML prompt spec

```bash
prompt-improver init specs/triage.yaml --name ticket-triage
```

## CLI Reference

| Command | Flags | Description |
| --- | --- | --- |
| `audit <input>` | `--format table\|json\|markdown`, `--input-format raw\|yaml`, `--min-score N`, `--fail-on-error`, `-o FILE` | Analyze a prompt across 8 axes and export a prompt card. Use `-` to read stdin. |
| `compile <input>` | `--target xml\|markdown\|yaml`, `--input-format raw\|yaml`, `--name NAME`, `--version VER`, `--no-boundary`, `-o FILE` | Compile a raw prompt or YAML spec into structured XML, Markdown, or versioned YAML. |
| `render <input>` | `--vars FILE`, `--var KEY=VALUE`, `--target auto\|raw\|xml\|markdown`, `--strict`, `--escape-delimiters`, `--format text\|json`, `-o FILE` | Validate template variables against a JSON payload and render the compiled prompt. |
| `init <output>` | `--name NAME`, `--force` | Write a starter versioned YAML prompt specification file. |

### Exit Codes

- `0`: Command succeeded (and met `--min-score` / `--fail-on-error` thresholds when auditing).
- `1`: Quality gate failed (`audit`) or payload validation failed (`render`).
- `2`: Usage error, missing input file, or malformed YAML/JSON input.

## Scoring Axes

| Axis | Max Score | What It Checks |
| --- | ---: | --- |
| Role Clarity | 12 | Explicit role/persona definition, domain specificity, upfront placement |
| Output Contract | 15 | Concrete format (JSON, YAML, Markdown, CSV), schema/field detail, absence of vague phrasing |
| Delimiter Hygiene | 12 | Balanced XML tags, closed code fences, structural segmentation on multi-line prompts |
| Variable Consistency | 13 | Uniform placeholder syntax, no empty/invalid names, declared vs. used alignment |
| Contradictory Constraints | 13 | Brevity vs. exhaustiveness, raw JSON vs. prose, grounding vs. speculation, impossible min/max bounds |
| Negative-Only Instructions | 10 | Prohibitions paired with positive replacements and balanced affirmative directive ratio |
| Context-Window Bloat | 12 | Filler phrasing, redundant emphasis, duplicate/near-duplicate lines, oversized paragraphs, token footprint |
| Injection Boundary | 13 | Isolating XML/fence framing for untrusted variables and explicit untrusted-data boundary policy |

## Python API

```python
from prompt_improver import analyze_prompt, compile_prompt, load_spec, render_prompt

spec = load_spec("specs/triage.yaml")
report = analyze_prompt(spec.raw_text, source_path=spec.source_path)
print(report.score, report.grade)

compiled_xml = compile_prompt(spec, target="xml")
rendered = render_prompt(spec, {"component": "api", "bug_report": "Timeout on /v1/jobs"})
assert rendered.valid
```

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
ruff format --check src tests
pytest -q
```

## License

MIT License. See [LICENSE](LICENSE).
