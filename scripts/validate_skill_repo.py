#!/usr/bin/env python3
"""Validate Databricks Agent Eval Skills repository structure.

Enforces meta-skill.md and docs/SKILL_AUTHORING_STANDARD.md rules:
- Frontmatter schema (name, description, tier, composes_with, databricks_artifacts, next_skills)
- Manifest ↔ frontmatter equality
- Cross-skill reference resolution
- File size cap (500 lines)
- Required sections, banned wisdom patterns, one-line anti-patterns
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

try:
    import yaml  # type: ignore
except ImportError:
    sys.stderr.write("Missing dependency: PyYAML. Install with `pip install pyyaml`.\n")
    sys.exit(2)

ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = ROOT / ".assistant" / "skills"
MANIFEST = ROOT / "skills_manifest.json"

NAME_RE = re.compile(r"^[a-z0-9-]+$")
FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)
VALID_TIERS = {"meta", "surface", "subsystem", "lifecycle"}
MAX_LINES = 500
MAX_DESC_LEN = 500
MIN_DESC_LEN = 80
ANTIPATTERN_LINE_MAX = 200

BANNED_PATTERNS = [
    (re.compile(r"\baccording to\b", re.IGNORECASE), "wisdom phrase 'according to'"),
    (re.compile(r"\bet al\.", re.IGNORECASE), "academic citation 'et al.'"),
    (re.compile(r"https?://arxiv\.org/", re.IGNORECASE), "arxiv link"),
    (re.compile(r"https?://hamel\.dev/"), "external blog citation"),
    (re.compile(r"\bit (is|'s) (important|critical|worth noting|generally)\b", re.IGNORECASE), "wisdom framing"),
    (re.compile(r"\b(generally speaking|as a rule of thumb)\b", re.IGNORECASE), "hedging filler"),
]

REQUIRED_SECTIONS = ["## Overview", "## Anti-Patterns"]
USE_WHEN_HEADERS = ["## Use when", "## When to use"]

SKILL_NAME_PREFIXES = (
    "evaluating-",
    "analyzing-",
    "auditing-",
    "calibrating-",
    "curating-",
    "debugging-",
    "defining-",
    "setting-",
    "synthesizing-",
    "writing-",
    "databricks-eval-",
    "routing-",
    "planning-",
)
BACKTICKED_TOKEN_RE = re.compile(r"`([a-z][a-z0-9-]+)`")
PY_FENCE_RE = re.compile(r"```python\n(.*?)\n```", re.DOTALL)


def parse_skill(path: Path) -> tuple[dict, str, list[str]]:
    raw = path.read_text(encoding="utf-8")
    m = FRONTMATTER_RE.match(raw)
    if not m:
        return {}, "", ["missing YAML frontmatter"]
    try:
        fm = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as e:
        return {}, "", [f"invalid YAML frontmatter: {e}"]
    return fm, m.group(2), []


def load_manifest() -> tuple[dict, list[str]]:
    if not MANIFEST.exists():
        return {}, ["skills_manifest.json missing"]
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8")), []
    except json.JSONDecodeError as e:
        return {}, [f"skills_manifest.json invalid JSON: {e}"]


def check_frontmatter(name: str, fm: dict, registry: set[str], skill_names: set[str]) -> list[str]:
    errs = []
    required = ["name", "description", "tier", "composes_with", "databricks_artifacts", "next_skills"]
    for field in required:
        if field not in fm:
            errs.append(f"frontmatter missing field: {field}")

    fm_name = fm.get("name")
    if fm_name and fm_name != name:
        errs.append(f"frontmatter name '{fm_name}' does not match folder")
    if fm_name and not NAME_RE.match(fm_name):
        errs.append(f"name '{fm_name}' must match {NAME_RE.pattern}")

    desc = fm.get("description", "") or ""
    if isinstance(desc, str):
        desc_norm = " ".join(desc.split())
        if len(desc_norm) < MIN_DESC_LEN:
            errs.append(f"description too short ({len(desc_norm)} < {MIN_DESC_LEN})")
        if len(desc_norm) > MAX_DESC_LEN:
            errs.append(f"description too long ({len(desc_norm)} > {MAX_DESC_LEN})")
        if "use when" not in desc_norm.lower():
            errs.append("description must contain 'Use when'")
        if "do not use when" not in desc_norm.lower() and "not use when" not in desc_norm.lower():
            errs.append("description must contain 'Do NOT use when'")

    tier = fm.get("tier")
    if tier and tier not in VALID_TIERS:
        errs.append(f"invalid tier '{tier}'; expected one of {sorted(VALID_TIERS)}")

    composes = fm.get("composes_with") or []
    if not isinstance(composes, list):
        errs.append("composes_with must be a list")
    else:
        for entry in composes:
            if not isinstance(entry, str) or ":" not in entry:
                errs.append(f"composes_with entry '{entry}' must be of form 'namespace:skill-id'")
            elif registry and entry not in registry:
                errs.append(f"composes_with entry '{entry}' not in manifest composes_with_registry")

    artifacts = fm.get("databricks_artifacts") or []
    if not isinstance(artifacts, list):
        errs.append("databricks_artifacts must be a list")
    elif len(artifacts) == 0 and tier != "meta":
        errs.append("non-meta skill must declare ≥1 databricks_artifacts entry")

    nexts = fm.get("next_skills") or []
    if not isinstance(nexts, list):
        errs.append("next_skills must be a list")
    else:
        for entry in nexts:
            if entry not in skill_names:
                errs.append(f"next_skills entry '{entry}' is not a known skill folder")

    return errs


def check_body(body: str, line_count: int) -> list[str]:
    errs = []
    if line_count > MAX_LINES:
        errs.append(f"file exceeds {MAX_LINES} lines ({line_count})")

    if not any(h in body for h in USE_WHEN_HEADERS):
        errs.append("missing '## Use when' section")
    if "## Do not use when" not in body:
        errs.append("missing '## Do not use when' section")
    for section in REQUIRED_SECTIONS:
        if section not in body:
            errs.append(f"missing '{section}' section")

    if "## Example prompts" in body:
        block = body.split("## Example prompts", 1)[1].split("\n## ", 1)[0]
        bullets = [ln for ln in block.splitlines() if re.match(r"^\s*[-*]\s+\S", ln)]
        if len(bullets) < 2:
            errs.append("'## Example prompts' must have ≥2 bullets")

    if "## Anti-Patterns" in body:
        block = body.split("## Anti-Patterns", 1)[1].split("\n## ", 1)[0]
        non_blank = [ln for ln in block.splitlines() if ln.strip()]
        for ln in non_blank:
            stripped = ln.strip()
            if not re.match(r"^[-*]\s+", stripped):
                errs.append(f"anti-pattern line is not a bullet: '{stripped[:60]}…'")
                break
            if len(stripped) > ANTIPATTERN_LINE_MAX:
                errs.append(f"anti-pattern bullet too long ({len(stripped)} > {ANTIPATTERN_LINE_MAX}): '{stripped[:60]}…'")
                break

    for pat, label in BANNED_PATTERNS:
        m = pat.search(body)
        if m:
            errs.append(f"banned pattern ({label}): '{m.group(0)}'")

    return errs


def check_body_skill_refs(body: str, skill_names: set[str]) -> list[str]:
    """Every backticked token that looks like a skill name (matches a known
    action-prefix used by this repo) must resolve to an existing skill folder.
    Catches stale or invented sibling IDs in body prose.
    """
    errs = []
    seen = set()
    for m in BACKTICKED_TOKEN_RE.finditer(body):
        tok = m.group(1)
        if tok in seen:
            continue
        if not any(tok.startswith(p) for p in SKILL_NAME_PREFIXES):
            continue
        if tok not in skill_names:
            errs.append(f"body references unknown skill `{tok}` (not a known skill folder)")
            seen.add(tok)
    return errs


def check_body_python_compiles(body: str) -> list[str]:
    """Every fenced ```python``` block must parse with ast.parse,
    and the union of all blocks must have no undefined name references.
    Catches placeholder code, undefined helpers, and syntax errors.
    """
    errs = []
    snippets = [m.group(1) for m in PY_FENCE_RE.finditer(body)]
    if not snippets:
        return errs

    for i, snippet in enumerate(snippets, start=1):
        try:
            ast.parse(snippet)
        except SyntaxError as e:
            line = e.lineno or 0
            errs.append(f"python fenced block #{i} fails to parse: line {line}: {e.msg}")

    combined = "\n\n".join(snippets)
    try:
        tree = ast.parse(combined)
    except SyntaxError:
        return errs

    defined: set[str] = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))
    # Databricks notebook globals available without import:
    defined |= {"spark", "dbutils", "display", "sc", "sqlContext", "table", "displayHTML", "getArgument"}
    used: list[tuple[str, int]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                defined.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in (
                    list(node.args.args)
                    + list(node.args.kwonlyargs)
                    + list(node.args.posonlyargs)
                ):
                    defined.add(arg.arg)
                if node.args.vararg:
                    defined.add(node.args.vararg.arg)
                if node.args.kwarg:
                    defined.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Lambda):
            for arg in node.args.args + node.args.kwonlyargs:
                defined.add(arg.arg)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                for n in ast.walk(tgt):
                    if isinstance(n, ast.Name):
                        defined.add(n.id)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            for n in ast.walk(node.target):
                if isinstance(n, ast.Name):
                    defined.add(n.id)
        elif isinstance(node, ast.For):
            for n in ast.walk(node.target):
                if isinstance(n, ast.Name):
                    defined.add(n.id)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for gen in node.generators:
                for n in ast.walk(gen.target):
                    if isinstance(n, ast.Name):
                        defined.add(n.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, ast.With):
            for item in node.items:
                if item.optional_vars:
                    for n in ast.walk(item.optional_vars):
                        if isinstance(n, ast.Name):
                            defined.add(n.id)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            used.append((node.func.id, getattr(node, "lineno", 0)))

    # Only flag undefined names appearing in call position. Placeholder
    # constants (typically ALL_CAPS) and unbound data references are noise.
    undef = sorted({name for name, _ in used} - defined)
    for name in undef:
        errs.append(f"python block calls undefined function: '{name}()'")
    return errs


def check_manifest_alignment(name: str, fm: dict, manifest: dict) -> list[str]:
    errs = []
    skills = {s["name"]: s for s in manifest.get("skills", [])}
    if name not in skills:
        return [f"missing entry in skills_manifest.json"]
    entry = skills[name]
    expected_path = f".assistant/skills/{name}"
    if entry.get("path") != expected_path:
        errs.append(f"manifest path '{entry.get('path')}' != '{expected_path}'")
    for field in ["description", "tier", "composes_with", "databricks_artifacts", "next_skills"]:
        if field not in entry:
            errs.append(f"manifest entry missing field: {field}")
            continue
        fm_val = fm.get(field)
        man_val = entry.get(field)
        if isinstance(fm_val, str):
            fm_val = " ".join(fm_val.split())
            man_val = " ".join((man_val or "").split())
        if fm_val != man_val:
            errs.append(f"manifest field '{field}' differs from frontmatter")
    return errs


def main() -> int:
    if not SKILLS_DIR.exists():
        print(f"FAIL: missing {SKILLS_DIR}")
        return 1

    manifest, manifest_errs = load_manifest()
    registry = set(manifest.get("composes_with_registry", []))
    skill_folders = sorted(p for p in SKILLS_DIR.iterdir() if p.is_dir())
    skill_names = {p.name for p in skill_folders}

    all_errs: list[tuple[str, str]] = [("(repo)", e) for e in manifest_errs]

    for folder in skill_folders:
        skill_file = folder / "SKILL.md"
        if not skill_file.exists():
            all_errs.append((folder.name, "missing SKILL.md"))
            continue
        line_count = sum(1 for _ in skill_file.open(encoding="utf-8"))
        fm, body, parse_errs = parse_skill(skill_file)
        for e in parse_errs:
            all_errs.append((folder.name, e))
        if not fm:
            continue
        for e in check_frontmatter(folder.name, fm, registry, skill_names):
            all_errs.append((folder.name, e))
        for e in check_body(body, line_count):
            all_errs.append((folder.name, e))
        for e in check_body_skill_refs(body, skill_names):
            all_errs.append((folder.name, e))
        for e in check_body_python_compiles(body):
            all_errs.append((folder.name, e))
        for e in check_manifest_alignment(folder.name, fm, manifest):
            all_errs.append((folder.name, e))

    if all_errs:
        print(f"Validation FAILED ({len(all_errs)} issue(s) across {len({n for n, _ in all_errs})} skills/files):")
        for name, err in all_errs:
            print(f"- {name}: {err}")
        return 1

    print(f"Validation passed: {len(skill_folders)} skills.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
