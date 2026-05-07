#!/usr/bin/env python3
"""List skills with frontmatter descriptions."""
from pathlib import Path
import re
import sys

try:
    import yaml  # type: ignore
except ImportError:
    sys.stderr.write("Missing dependency: PyYAML. Install with `pip install pyyaml`.\n")
    sys.exit(2)

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".assistant" / "skills"
FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)

for folder in sorted(p for p in SKILLS.iterdir() if p.is_dir()):
    text = (folder / "SKILL.md").read_text(encoding="utf-8")
    m = FRONTMATTER_RE.match(text)
    if not m:
        continue
    fm = yaml.safe_load(m.group(1)) or {}
    desc = " ".join((fm.get("description") or "").split())
    tier = fm.get("tier") or "?"
    print(f"- [{tier}] {fm.get('name')}: {desc}")
