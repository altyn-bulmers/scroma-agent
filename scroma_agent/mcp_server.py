"""scROMA MCP server: the skill's steps as MCP tools over stdio.

  python -m scroma_agent.mcp_server --data DATA.h5ad --gmt GENESETS.gmt --out OUT

The tools take no file paths: they read --data and --gmt, write full tables to --out and
return compact summaries. The server's instructions and tool descriptions are rendered
from guidance.md, the text that SKILL.md is rendered from, and read_guide returns the
whole guide. stdout carries protocol messages only: scroma's printed output goes to
OUT/scroma_log.txt (core.stdout_redirected), and mcp>=2 also diverts file descriptor 1
to stderr while it serves.
"""
from __future__ import annotations

import argparse
import sys
import threading
import traceback
from pathlib import Path
from typing import Annotated

from pydantic import Field

from . import guidance

SERVER_NAME = "scroma"


def _server_class():
    try:
        from mcp.server.mcpserver import MCPServer  # mcp >= 2
        return MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # mcp 1.x
        return FastMCP


def build_server(data: str, gmt: str, out: str):
    out_dir = Path(out)
    # mcp>=2 runs sync tools in worker threads, so a call repeated after a client timeout could score the
    # same compartment twice at once; scoring and contrasts therefore run one call at a time.
    busy = threading.Lock()

    def safe(fn, *args, **kwargs) -> str:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # the agent gets one line; the traceback goes to a file
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "error.log").write_text(traceback.format_exc())
            except OSError:
                pass
            return f"ERROR: {type(exc).__name__}: {exc}"

    def scored_in_child(compartment_key: str, condition_key: str, donor_key: str) -> str:
        """api.score in a child Python process, as the skill's score script runs it: a fresh process whose main
        thread owns scroma's worker pool and output redirection, apart from the server's stdio and memory."""
        import subprocess
        out_dir.mkdir(parents=True, exist_ok=True)
        reply = out_dir / ".score_reply.txt"
        reply.unlink(missing_ok=True)
        code = ("import sys, pathlib; from scroma_agent import api; "
                "pathlib.Path(sys.argv[1]).write_text(api.score(sys.argv[2], sys.argv[3], sys.argv[4], "
                "compartment_key=sys.argv[5], condition_key=sys.argv[6], donor_key=sys.argv[7]))")
        proc = subprocess.run([sys.executable, "-c", code, str(reply), data, gmt, str(out_dir), compartment_key,
                               condition_key, donor_key],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if proc.returncode == 0 and reply.exists():
            text = reply.read_text()
            reply.unlink(missing_ok=True)
            return text
        try:
            (out_dir / "error.log").write_text(proc.stderr)
        except OSError:
            pass
        lines = [line for line in proc.stderr.strip().splitlines() if line.strip()]
        return f"ERROR: {lines[-1] if lines else f'the scoring process ended with status {proc.returncode}'}"

    server = _server_class()(name=SERVER_NAME, instructions=guidance.mcp_instructions())
    tool = server.tool

    @tool(name="read_guide", description=guidance.tool_description("guide"), structured_output=False)
    def read_guide() -> str:
        return guidance.render_mcp_guide()

    @tool(name="describe_data", description=guidance.tool_description("describe"), structured_output=False)
    def describe_data() -> str:
        from . import api
        return safe(api.describe, data, gmt)

    @tool(name="score_pathways", description=guidance.tool_description("score"), structured_output=False)
    def score_pathways(
        compartment_key: Annotated[str, Field(description="obs column with the compartment of each cell")] = "compartment",
        condition_key: Annotated[str, Field(description="obs column with the condition of each cell")] = "condition",
        donor_key: Annotated[str, Field(description="obs column with the donor of each cell")] = "donor",
    ) -> str:
        with busy:
            return scored_in_child(compartment_key, condition_key, donor_key)

    @tool(name="contrast_conditions", description=guidance.tool_description("contrast"), structured_output=False)
    def contrast_conditions(
        reference: Annotated[str, Field(description="label of the reference condition")] = "reference",
        condition_key: Annotated[str, Field(description="obs column with the condition of each cell")] = "condition",
        donor_key: Annotated[str, Field(description="obs column with the donor of each cell")] = "donor",
    ) -> str:
        from . import api
        with busy:
            return safe(api.contrast, data, out_dir, condition_key=condition_key, reference=reference,
                        donor_key=donor_key)

    @tool(name="get_table", description=guidance.tool_description("table"), structured_output=False)
    def get_table(
        table: Annotated[str, Field(description="activity, contrasts or gene_weights")] = "contrasts",
        condition: Annotated[str, Field(description="condition label(s), comma-separated; empty for all")] = "",
        compartment: Annotated[str, Field(description="compartment label(s), comma-separated; empty for all")] = "",
        gene_set: Annotated[str, Field(description="gene-set name(s), comma-separated; empty for all")] = "",
        active_only: Annotated[bool, Field(description="keep active gene sets only")] = False,
        sort_by: Annotated[str, Field(description="column to sort by; empty for the default")] = "",
        top_n: Annotated[int, Field(description="number of rows to return", ge=1, le=500)] = 20,
    ) -> str:
        from . import api
        return safe(api.table, out_dir, table, condition or None, compartment or None, gene_set or None,
                    active_only, sort_by or None, top_n)

    return server


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True, help="AnnData file (.h5ad)")
    p.add_argument("--gmt", required=True, help="gene-set file (.gmt)")
    p.add_argument("--out", required=True, help="writable folder for the tables")
    a = p.parse_args(argv)
    import warnings

    warnings.filterwarnings("ignore")
    build_server(a.data, a.gmt, a.out).run("stdio")


if __name__ == "__main__":
    sys.exit(main())
