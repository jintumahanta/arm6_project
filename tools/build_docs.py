#!/usr/bin/env python3
"""Fill {{section.key|format}} placeholders in docs/templates/*.md from docs/results.json.

Example placeholder:  {{ik.time_best_solution_us|.0f}}   or   {{torque.joints.1.required_with_SF_Nm|.1f}}
So the README numbers can never drift from what the analysis actually measured.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = json.loads((ROOT / "docs" / "results.json").read_text())
PAT = re.compile(r"\{\{\s*([\w.\-]+)\s*(?:\|\s*([^}]*?))?\s*\}\}")


def lookup(path):
    v = RES
    for k in path.split("."):
        v = v[int(k)] if isinstance(v, list) else v[k]
    return v


def fill(text):
    def rep(m):
        v = lookup(m.group(1))
        fmt = m.group(2)
        return format(v, fmt) if fmt else str(v)
    return PAT.sub(rep, text)


def main():
    for tpl in sorted((ROOT / "docs" / "templates").glob("*.md")):
        out = ROOT / ("README.md" if tpl.name == "README.md" else f"docs/{tpl.name}")
        out.write_text(fill(tpl.read_text(encoding="utf-8")), encoding="utf-8")
        print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
