"""SKILL.md and the MCP texts are rendered from guidance.md."""
from __future__ import annotations

import re

from conftest import REPO
from scroma_agent import guidance

SKILL = REPO / "skills" / "scroma"


def _frontmatter(text: str):
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    assert m, "SKILL.md must start with frontmatter"
    fields = dict(line.split(": ", 1) for line in m.group(1).splitlines())
    return fields, text[m.end():]


def _section(text: str, heading: str) -> str:
    return text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]


def test_skill_md_is_rendered_from_guidance():
    assert (SKILL / "SKILL.md").read_text() == guidance.render_skill()


def test_frontmatter_and_size():
    fields, body = _frontmatter((SKILL / "SKILL.md").read_text())
    assert set(fields) == {"name", "description"}
    assert fields["name"] == "scroma"
    assert len(fields["description"]) <= 1024
    assert ": " not in fields["description"] and not fields["description"].startswith(("'", '"'))
    assert len(body.splitlines()) < 500


def test_description_fits_a_skill_and_a_server():
    desc = guidance.description()
    assert "script" not in desc.lower() and "tool" not in desc.lower()
    assert desc in guidance.mcp_instructions()


def test_skill_and_server_give_the_same_guidance():
    skill, server = guidance.render_skill(), guidance.render_mcp_guide()
    for heading in ("When to use", "Outputs", "How to decide", "Pitfalls"):
        assert _section(skill, heading) == _section(server, heading), heading
    for step in ("guide", "describe", "score", "contrast", "table"):
        assert guidance.tool_description(step)
    assert "{{" not in skill and "{{" not in server


def test_scripts_stay_inside_their_folder():
    for path in (SKILL / "scripts").glob("*.py"):
        code = path.read_text()
        assert "parents[" not in code and "'..'" not in code and '".."' not in code, path
