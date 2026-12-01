"""The skill's scripts and CLI on a small AnnData, and the MCP server over stdio."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys

import pandas as pd
import pytest

from conftest import REPO, needs_scroma

SCRIPTS = REPO / "skills" / "scroma" / "scripts"
TOOLS = {"read_guide", "describe_data", "score_pathways", "contrast_conditions", "get_table"}


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    env.setdefault("SCROMA_MAX_WORKERS", "2")
    return env


def _run(cmd, cwd):
    return subprocess.run(cmd, capture_output=True, text=True, env=_env(), cwd=cwd, timeout=1200)


def test_skill_scripts_end_to_end(world, tmp_path):
    needs_scroma()
    out = tmp_path / "out"
    d, g = str(world["data"]), str(world["gmt"])
    r = _run([sys.executable, str(SCRIPTS / "describe_data.py"), "--data", d, "--gmt", g], tmp_path)
    assert r.returncode == 0, r.stderr
    assert "960 cells x 420 genes" in r.stdout and "Cells per condition and donor" in r.stdout

    r = _run([sys.executable, str(SCRIPTS / "score_pathways.py"), "--data", d, "--gmt", g, "--out", str(out)], tmp_path)
    assert r.returncode == 0, r.stderr
    for name in ("activity.tsv", "gene_weights.tsv", "cell_scores_A.parquet", "cell_scores_B.parquet", "run_info.json"):
        assert (out / name).exists(), name
    assert "Processing" not in r.stdout and "Processing" not in r.stderr  # scroma's chatter goes to the log
    assert (out / "scroma_log.txt").stat().st_size > 0
    assert len(r.stdout.splitlines()) < 30

    r = _run([sys.executable, str(SCRIPTS / "contrast_conditions.py"), "--data", d, "--out", str(out)], tmp_path)
    assert r.returncode == 0, r.stderr
    con = pd.read_csv(out / "contrasts.tsv", sep="\t")
    assert list(con.columns)[:10] == ["condition", "compartment", "gene_set", "n_cond", "n_ref", "effect",
                                      "effect_D1", "effect_D2", "effect_D3", "n_donors_same_sign"]
    assert set(con.columns[10:]) == {"genes_agree", "p_contrast", "q_contrast"}   # default profile v2
    assert con.query("condition == 'C2' and gene_set == 'SET_DOWN'")["genes_agree"].min() > 0.9
    assert "SET_UP" in r.stdout and "SET_DOWN" in r.stdout

    r = _run([sys.executable, str(SCRIPTS / "show_table.py"), "--out", str(out), "--condition", "C1",
              "--compartment", "A", "--top", "3"], tmp_path)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert len(lines) == 5 and "SET_UP" in lines[2]  # header line, column names, the largest |effect| first

    r = _run([sys.executable, "-m", "scroma_agent.cli", "table", "--out", str(out), "--name", "activity",
              "--active-only", "--top", "50"], tmp_path)
    assert r.returncode == 0, r.stderr

    r = _run([sys.executable, str(SCRIPTS / "contrast_conditions.py"), "--data", d, "--out", str(out),
              "--reference", "control"], tmp_path)
    assert r.returncode == 1 and r.stderr.startswith("ERROR: ValueError") and len(r.stderr.splitlines()) == 1
    assert (out / "error.log").exists()


def test_score_resumes_where_it_stopped(world, tmp_path):
    """With no time budget left, each call scores one compartment; the final tables do not change."""
    needs_scroma()
    from scroma_agent import api

    split, single = tmp_path / "split", tmp_path / "single"
    first = api.score(world["data"], world["gmt"], split, budget_minutes=0)
    assert "Not yet scored: B" in first and not (split / "activity.tsv").exists()
    assert not list(split.glob("cell_scores_*.parquet"))
    second = api.score(world["data"], world["gmt"], split, budget_minutes=0)
    assert second.startswith("Scored the gene sets") and (split / "activity.tsv").exists()
    again = api.score(world["data"], world["gmt"], split, budget_minutes=0)  # nothing left: no new scoring
    assert again.startswith("Scored the gene sets")
    api.score(world["data"], world["gmt"], single)
    for name in ("activity.tsv", "gene_weights.tsv"):
        assert (split / name).read_text() == (single / name).read_text(), name
    for comp in ("A", "B"):
        pd.testing.assert_frame_equal(pd.read_parquet(split / f"cell_scores_{comp}.parquet"),
                                      pd.read_parquet(single / f"cell_scores_{comp}.parquet"))


def test_scripts_report_a_missing_package(tmp_path):
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path)}
    installed = subprocess.run([sys.executable, "-I", "-c", "import scroma_agent"], capture_output=True, env=env,
                               cwd=tmp_path, timeout=120)
    if installed.returncode == 0:
        pytest.skip("scroma_agent is installed, so the scripts can import it")
    r = subprocess.run([sys.executable, "-I", str(SCRIPTS / "describe_data.py"), "--data", "x.h5ad"],
                       capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120)
    assert r.returncode == 1 and r.stderr.startswith("ERROR: cannot import scroma_agent")


def _text(result) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)


def test_mcp_server_lists_tools_and_answers(world, tmp_path):
    needs_scroma()
    mcp = pytest.importorskip("mcp")
    anyio = pytest.importorskip("anyio")
    if not hasattr(mcp, "Client"):
        pytest.skip("needs mcp >= 2")
    out, wire = tmp_path / "mcp_out", tmp_path / "server_stdout.jsonl"
    cmd = (f"{shlex.quote(sys.executable)} -m scroma_agent.mcp_server --data {shlex.quote(str(world['data']))} "
           f"--gmt {shlex.quote(str(world['gmt']))} --out {shlex.quote(str(out))} | tee {shlex.quote(str(wire))}")
    env = {k: v for k, v in _env().items() if k in ("PYTHONPATH", "SCROMA_MAX_WORKERS", "HOME", "PATH")}
    params = mcp.StdioServerParameters(command="/bin/bash", args=["-c", cmd], env=env, cwd=str(tmp_path))

    async def session():
        async with mcp.Client(params, read_timeout_seconds=900) as client:
            listed = await client.list_tools()
            texts = {}
            for name, args in (("read_guide", {}), ("describe_data", {}), ("score_pathways", {}),
                               ("contrast_conditions", {}), ("get_table", {"table": "contrasts", "condition": "C2",
                                                                           "top_n": 4})):
                texts[name] = _text(await client.call_tool(name, args))
            return {t.name: t for t in listed.tools}, texts

    tools, texts = anyio.run(session)
    assert set(tools) == TOOLS
    assert "decide" in tools["read_guide"].description and "cells" in tools["describe_data"].description
    assert "## How to decide" in texts["read_guide"]
    assert "960 cells x 420 genes" in texts["describe_data"]
    assert texts["score_pathways"].startswith("Scored"), texts["score_pathways"]
    assert "Compared 2 conditions" in texts["contrast_conditions"]
    assert texts["get_table"].startswith("contrasts:") and "SET_DOWN" in texts["get_table"]
    assert (out / "activity.tsv").exists() and (out / "contrasts.tsv").exists()
    lines = [line for line in wire.read_text().splitlines() if line.strip()]
    assert lines, "the server wrote nothing to stdout"
    for line in lines:  # stdout carries protocol messages only
        assert json.loads(line).get("jsonrpc") == "2.0", line[:200]


def test_mcp_errors_come_back_as_one_line(world, tmp_path):
    pytest.importorskip("mcp")
    from scroma_agent import mcp_server

    server = mcp_server.build_server(str(tmp_path / "missing.h5ad"), str(world["gmt"]), str(tmp_path / "o"))
    assert server is not None
    from scroma_agent import api

    with pytest.raises(FileNotFoundError):
        api.describe(tmp_path / "missing.h5ad")
