"""Render guidance.md, the one source text of the scROMA guidance.

SKILL.md and the MCP server's instructions, tool descriptions and read_guide text are
generated from it, so the skill and the server give the same guidance; only the way a
step is run differs (a script or a tool). Settings come from settings.py.

  python -m scroma_agent.guidance --write-skill skills/scroma/SKILL.md
  python -m scroma_agent.guidance --check-skill skills/scroma/SKILL.md
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from . import settings

SOURCE = Path(__file__).with_name("guidance.md")
SKILL_NAME = "scroma"
TITLE = "scROMA pathway activity"

SCRIPT_USAGE = {
    "describe": "python scripts/describe_data.py --data DATA.h5ad --gmt GENESETS.gmt",
    "score": "python scripts/score_pathways.py --data DATA.h5ad --gmt GENESETS.gmt --out OUT",
    "contrast": "python scripts/contrast_conditions.py --data DATA.h5ad --out OUT [--reference reference]",
    "table": ("python scripts/show_table.py --out OUT [--name contrasts|activity|gene_weights] [--condition C] "
              "[--compartment K] [--gene-set S] [--active-only] [--sort-by COLUMN] [--top 20]"),
}
TOOL_NAMES = {"guide": "read_guide", "describe": "describe_data", "score": "score_pathways",
              "contrast": "contrast_conditions", "table": "get_table"}
TOOL_USAGE = {
    "guide": "read_guide()",
    "describe": "describe_data()",
    "score": 'score_pathways(compartment_key="compartment")',
    "contrast": 'contrast_conditions(reference="reference", condition_key="condition", donor_key="donor")',
    "table": ('get_table(table="contrasts", condition="", compartment="", gene_set="", active_only=false, '
              'sort_by="", top_n=20)'),
}
SKILL_INTRO = (
    "The scripts are in this skill's scripts/ folder; run them with python from any folder. Give the data and "
    "gene-set files with their full paths. OUT is a writable folder: the scripts create it, and every step must use "
    "the same OUT. The label columns default to condition, donor and compartment; change them with "
    "--condition-key, --donor-key and --compartment-key. Each script prints a short summary; after an error it "
    "prints one line that starts with ERROR.")
TOOLS_INTRO = (
    "The server reads the data and gene-set files it was started with and writes the full tables to its output "
    "folder, whose path the score step prints; you can also read them from the shell, for example with pandas. "
    "The label columns default to condition, donor and compartment. Each tool returns a short summary; after an "
    "error it returns one line that starts with ERROR.")


def method_text(batch_key=None, batch_method="residualized", protect_key=None) -> str:
    if batch_key is None:
        return "no batch correction"
    if batch_method == "residualized" and protect_key is None:
        return f"correction for the '{batch_key}' label within each gene set (residualization)"
    from .calibration import PROTECTING

    names = {"residualized": "residualization", "harmony": "Harmony-like correction",
             "harmonylike": "Harmony-like correction", "combat": "ComBat", "mnn": "mutual nearest neighbours",
             "centered": "centring each batch", "weighted": "batch weighting"}
    text = f"correction for the '{batch_key}' label within each gene set ({names.get(batch_method, batch_method)})"
    if protect_key is None:
        return text
    if batch_method in PROTECTING:
        return f"{text}, which keeps the differences between '{protect_key}' levels"
    return f"{text}; this method cannot keep the differences between '{protect_key}' levels"


def values(target: str) -> dict:
    """Placeholder values. The default profile's settings (settings.DEFAULT_PROFILE) fill the method; with
    profile v2 the rule values come from settings.RULE_V2 and the calibration from settings.CALIBRATED."""
    rec = settings.PROFILES[settings.DEFAULT_PROFILE]
    v = {"iters": str(rec["iters"]), "q": f"{settings.Q_THRESHOLD:g}", "min_cells": str(settings.MIN_CELLS_CONTRAST),
         "min_genes": str(settings.MIN_GENES), "min_effect": f"{settings.MIN_EFFECT:g}",
         "min_donor_effect": f"{settings.MIN_DONOR_EFFECT:g}", "min_cell_pct": f"{100 * rec['min_cell_frac']:g}",
         "method": method_text(rec["batch_key"], rec.get("batch_method", "residualized"), rec.get("protect_key")),
         "minutes": settings.MINUTES_PER_7000_CELLS,
         "budget": f"{settings.SCORE_BUDGET_MINUTES:g}", "min_effect_small": f"{settings.MIN_EFFECT_SMALL:g}",
         "small_group": str(settings.SMALL_GROUP), "standout": f"{settings.STANDOUT_RATIO:g}",
         "min_agree": f"{settings.MIN_GENES_AGREE:g}"}
    if "calibration" in rec:
        rule, cal = settings.RULE_V2, rec["calibration"]
        k = rule.get("top_k") or (1 if rule.get("top_only") else None)
        floor = float(rule["min_donor_effect"])
        v.update(n_random=str(cal["n_random"]), max_q=f"{rule['max_q']:g}",
                 min_agree=f"{rule['min_genes_agree']:g}", min_donors=str(rule["min_donors"]),
                 donor_rule=("all of them have an effect of the same sign" + (
                     f" and of at least {floor:g} in absolute value" if floor > 0 else "")),
                 top_rule=("it is the set with the largest |effect| of its condition and compartment" if k == 1 else
                           f"its |effect| ranks among the {k} largest of its condition and compartment" if k else
                           "it may be any set of its condition and compartment"))
    if target == "skill":
        v.update(describe="`scripts/describe_data.py`", score="`scripts/score_pathways.py`",
                 contrast="`scripts/contrast_conditions.py`", table="`scripts/show_table.py`", out="OUT",
                 steps_noun="scripts")
    elif target == "mcp":
        v.update({k: f"the {name} tool" for k, name in TOOL_NAMES.items()}, out="the output folder", steps_noun="tools")
    else:
        raise ValueError(target)
    return v


def fill(text: str, vals: dict) -> str:
    def rep(m):
        if m.group(1) not in vals:
            raise KeyError(f"guidance.md uses an unknown placeholder {{{{{m.group(1)}}}}}")
        return vals[m.group(1)]
    return re.sub(r"\{\{(\w+)\}\}", rep, text)


def parse(text: str | None = None):
    """Return (description, body sections before '## Steps', {step: text})."""
    text = SOURCE.read_text() if text is None else text
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if not m:
        raise ValueError("guidance.md must start with a --- block that holds the description")
    desc = m.group(1).split("description:", 1)[1].strip()
    body = text[m.end():]
    head, _, steps_text = body.partition("\n## Steps\n")
    steps = {}
    for block in re.split(r"\n### ", "\n" + steps_text.strip()):
        if block.strip():
            name, _, txt = block.partition("\n")
            steps[name.strip()] = " ".join(txt.split())
    return desc, head.strip(), steps


def description() -> str:
    return parse()[0]


def render_skill() -> str:
    desc, head, steps = parse()
    vals = values("skill")
    lines = ["---", f"name: {SKILL_NAME}", f"description: {desc}", "---", "", f"# {TITLE}", "", fill(head, vals), "",
             "## Scripts", "", SKILL_INTRO, ""]
    for step in ("describe", "score", "contrast", "table"):
        lines += [f"- `{SCRIPT_USAGE[step]}`", f"  {fill(steps[step], vals)}"]
    return "\n".join(lines) + "\n"


def render_mcp_guide() -> str:
    _, head, steps = parse()
    vals = values("mcp")
    lines = [f"# {TITLE}", "", fill(head, vals), "", "## Tools", "", TOOLS_INTRO, ""]
    for step in ("guide", "describe", "score", "contrast", "table"):
        lines += [f"- `{TOOL_USAGE[step]}`", f"  {fill(steps[step], vals)}"]
    return "\n".join(lines) + "\n"


def mcp_instructions() -> str:
    return f"{description()} Call read_guide first: it explains the workflow, the tables and how to decide."


def tool_description(step: str) -> str:
    return fill(parse()[2][step], values("mcp"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--write-skill", type=Path)
    p.add_argument("--check-skill", type=Path)
    p.add_argument("--print", choices=["skill", "mcp"])
    a = p.parse_args(argv)
    if a.write_skill:
        a.write_skill.write_text(render_skill())
    if a.check_skill:
        if a.check_skill.read_text() != render_skill():
            print(f"{a.check_skill} differs from guidance.md; run --write-skill", file=sys.stderr)
            return 1
    if a.print:
        print(render_skill() if a.print == "skill" else render_mcp_guide())
    return 0


if __name__ == "__main__":
    sys.exit(main())
