"""Docs consistency checker for the Idem repo.

Checks:
- Every FR/NFR/D/G/DG/TC/AT/J/A (and DS/AN/SP/M/T/R/V/VT) ID referenced is defined.
- No ID is defined in two documents (or twice in one document).
- No broken markdown links.
- No referenced repo path is missing.
- Schema top-level fields and required fields match docs/06_observation_schema.md.
- The doc 07 test-case table (ids, expected outcomes, expected reasons) matches
  tests/data/policy_cases.json.

Run: python scripts/check_docs.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
SCHEMA_PATH = ROOT / "schemas" / "observation.schema.json"
DOC06_PATH = DOCS_DIR / "06_observation_schema.md"
DOC07_PATH = DOCS_DIR / "07_decision_policy.md"
POLICY_CASES_PATH = ROOT / "tests" / "data" / "policy_cases.json"

ID_PATTERN = re.compile(r"\b(FR|NFR|DG|TC|AT|DS|AN|SP|VT|D|G|J|A|M|T|R|V)-\d{1,3}\b")
ID_DEF_PATTERN = re.compile(
    r"^\s*\|\s*([A-Z]{1,3}-\d{1,3})\s*\||^\#{1,6}\s+([A-Z]{1,3}-\d{1,3})(?=$|\s|[.:\u2014-])"
)
LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
BACKTICK_PATTERN = re.compile(r"`([^`]+)`")
PATH_EXTENSIONS = (".md", ".json", ".yaml", ".yml", ".toml", ".txt", ".py", ".pdf", ".cfg", ".ini")
# Report output names that appear as examples, not repo files.
EXAMPLE_FILENAMES = {"metrics.json", "run.json", "report.json", "report.md"}


def markdown_files() -> list[Path]:
    files = sorted(DOCS_DIR.glob("*.md"))
    readme = ROOT / "README.md"
    if readme.exists():
        files.append(readme)
    return files


def line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def check_ids(files: list[Path]) -> list[str]:
    errors: list[str] = []
    defined: dict[str, list[str]] = {}
    referenced: dict[str, list[str]] = {}

    for path in files:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT).as_posix()
        for number, line in enumerate(text.splitlines(), start=1):
            definition = ID_DEF_PATTERN.match(line)
            if definition:
                defined_id = definition.group(1) or definition.group(2)
                defined.setdefault(defined_id, []).append(f"{rel}:{number}")
                continue
            for match in ID_PATTERN.finditer(line):
                referenced.setdefault(match.group(0), []).append(f"{rel}:{number}")

    for token, locs in sorted(referenced.items()):
        if token not in defined:
            errors.append(f"ID {token} is referenced but not defined: {', '.join(locs[:3])}")

    for token, locs in sorted(defined.items()):
        docs = {loc.split(":", 1)[0] for loc in locs}
        if len(locs) > 1:
            errors.append(f"ID {token} is defined {len(locs)} times: {', '.join(locs)}")
        if len(docs) > 1:
            errors.append(f"ID {token} is defined in more than one document: {', '.join(locs)}")

    return errors


def check_links_and_paths(files: list[Path]) -> list[str]:
    errors: list[str] = []

    for path in files:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT).as_posix()

        for match in LINK_PATTERN.finditer(text):
            target = match.group(1)
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_path = target.split("#", 1)[0]
            if not target_path:
                continue
            resolved = (path.parent / target_path).resolve()
            if not resolved.exists():
                errors.append(f"{rel}:{line_of(text, match.start())}: broken link '{target}'")

        for match in BACKTICK_PATTERN.finditer(text):
            token = match.group(1).strip()
            if not token or " " in token or "*" in token or "\\" in token:
                continue
            if token.startswith(("http://", "https://")):
                continue
            if token in EXAMPLE_FILENAMES:
                continue
            looks_like_path = "/" in token or token.endswith(PATH_EXTENSIONS)
            if not looks_like_path:
                continue
            candidates = [
                ROOT / token,
                path.parent / token,
                DOCS_DIR / token,
            ]
            if not any(candidate.exists() for candidate in candidates):
                errors.append(
                    f"{rel}:{line_of(text, match.start())}: referenced path missing: `{token}`"
                )

    return errors


def check_schema_matches_doc06() -> list[str]:
    errors: list[str] = []
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    doc_text = DOC06_PATH.read_text(encoding="utf-8")

    properties = set(schema.get("properties", {}))
    required = set(schema.get("required", []))

    missing_props = required - properties
    if missing_props:
        errors.append(f"Schema required fields not in properties: {sorted(missing_props)}")

    # Required-fields table in doc 06: first table whose first header cell is "Field".
    required_table_fields: set[str] | None = None
    lines = doc_text.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == "| Field | Type | Rule | BP |":
            fields: set[str] = set()
            for row in lines[index + 2 :]:
                if not row.startswith("|"):
                    break
                cell = row.split("|")[1].strip().strip("`")
                if cell:
                    fields.add(cell)
            required_table_fields = fields
            break

    if required_table_fields is None:
        errors.append("doc 06: required-fields table not found")
    else:
        if required_table_fields != required:
            errors.append(
                "doc 06 required table differs from schema required: "
                f"doc-only={sorted(required_table_fields - required)} "
                f"schema-only={sorted(required - required_table_fields)}"
            )

    backticked = set(BACKTICK_PATTERN.findall(doc_text))
    missing_in_doc = sorted(prop for prop in properties if prop not in backticked)
    if missing_in_doc:
        errors.append(f"doc 06 does not mention schema fields: {missing_in_doc}")

    schema_version = schema.get("properties", {}).get("schema_version", {}).get("const")
    if schema_version is None:
        errors.append("schema has no schema_version const")
    elif f"`{schema_version}`" not in doc_text:
        errors.append(f"doc 06 does not state schema version `{schema_version}`")

    return errors


def _doc07_cases() -> dict[str, tuple[str, str]]:
    """Parse the doc 07 section 7 table: id -> (expected outcome, expected reason)."""
    text = DOC07_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    rows: dict[str, tuple[str, str]] = {}
    in_table = False
    for line in lines:
        if line.strip().startswith("| ID | Quality |"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) < 7 or not re.fullmatch(r"TC-\d{1,3}", cells[0]):
                continue
            outcome_cell, reason_cell = cells[5], cells[6]
            outcome_match = re.search(r"`([^`]+)`", outcome_cell)
            reason_match = re.search(r"`?([a-z][a-z0-9_]+)`?", reason_cell)
            outcome = outcome_match.group(1) if outcome_match else outcome_cell
            reason = reason_match.group(1) if reason_match else reason_cell
            rows[cells[0]] = (outcome, reason)
    return rows


def check_policy_cases() -> list[str]:
    errors: list[str] = []
    if not POLICY_CASES_PATH.exists():
        return [f"missing policy cases file: {POLICY_CASES_PATH.relative_to(ROOT).as_posix()}"]

    data = json.loads(POLICY_CASES_PATH.read_text(encoding="utf-8"))
    json_cases: dict[str, tuple[str, str]] = {}
    for section in ("cases", "config_cases"):
        for case in data.get(section, []):
            case_id = case["id"]
            if case_id in json_cases:
                errors.append(f"policy_cases.json: duplicate id {case_id}")
            json_cases[case_id] = (case["expected_outcome"], case["expected_reason"])

    doc_cases = _doc07_cases()
    if not doc_cases:
        errors.append("doc 07: test-case table (section 7) not found")
        return errors

    only_doc = sorted(set(doc_cases) - set(json_cases))
    only_json = sorted(set(json_cases) - set(doc_cases))
    if only_doc:
        errors.append(f"doc 07 TC ids missing from policy_cases.json: {only_doc}")
    if only_json:
        errors.append(f"policy_cases.json ids missing from doc 07 table: {only_json}")

    for case_id in sorted(set(doc_cases) & set(json_cases)):
        doc_outcome, doc_reason = doc_cases[case_id]
        json_outcome, json_reason = json_cases[case_id]
        if doc_outcome != json_outcome:
            errors.append(
                f"{case_id}: doc 07 outcome {doc_outcome!r} != policy_cases.json {json_outcome!r}"
            )
        if doc_reason != json_reason:
            errors.append(
                f"{case_id}: doc 07 reason {doc_reason!r} != policy_cases.json {json_reason!r}"
            )
    return errors


def main() -> int:
    files = markdown_files()
    errors = []
    errors.extend(check_ids(files))
    errors.extend(check_links_and_paths(files))
    errors.extend(check_schema_matches_doc06())
    errors.extend(check_policy_cases())

    if errors:
        print(f"FAIL: {len(errors)} problem(s)")
        for error in errors:
            print(f"  - {error}")
        return 1

    print(
        f"OK: {len(files)} markdown files checked; IDs, links, paths, schema/doc 06 "
        "and doc 07 policy cases match."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
