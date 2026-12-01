"""Command line for the scROMA skill's scripts.

  python -m scroma_agent.cli describe --data DATA.h5ad [--gmt GENESETS.gmt]
  python -m scroma_agent.cli score    --data DATA.h5ad --gmt GENESETS.gmt --out OUT [--profile v1|v2]
  python -m scroma_agent.cli contrast --data DATA.h5ad --out OUT [--reference reference]
  python -m scroma_agent.cli table    --out OUT [--name contrasts] [--condition C] [--top 20] ...

Each command prints a compact summary and writes full tables to OUT. Errors print one
line to stderr (the traceback goes to OUT/error.log) and the exit status is 1.
"""
from __future__ import annotations

import argparse
import sys
import traceback
import warnings
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scroma_agent.cli", description="scROMA pathway activity per compartment")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("describe", help="summarise the data")
    d.add_argument("--data", required=True, help="AnnData file (.h5ad)")
    d.add_argument("--gmt", default=None, help="gene-set file (.gmt), to count genes found per set")
    d.add_argument("--condition-key", default="condition")
    d.add_argument("--compartment-key", default="compartment")
    d.add_argument("--donor-key", default="donor")

    s = sub.add_parser("score", help="run scROMA per compartment")
    s.add_argument("--data", required=True)
    s.add_argument("--gmt", required=True)
    s.add_argument("--out", required=True, help="writable output folder")
    s.add_argument("--compartment-key", default="compartment")
    s.add_argument("--profile", default=None, choices=["v1", "v2"],
                   help="settings profile (default: settings.DEFAULT_PROFILE); v2 adds random gene sets for "
                        "the calibrated contrast and protects the condition from batch correction")
    s.add_argument("--condition-key", default="condition", help="with --profile v2: the condition column")
    s.add_argument("--donor-key", default="donor", help="with --profile v2: the donor column")

    c = sub.add_parser("contrast", help="compare each condition with the reference per donor")
    c.add_argument("--data", required=True)
    c.add_argument("--out", required=True, help="folder that holds the score tables")
    c.add_argument("--condition-key", default="condition")
    c.add_argument("--reference", default="reference")
    c.add_argument("--donor-key", default="donor")

    t = sub.add_parser("table", help="filter, sort and show rows of a result table")
    t.add_argument("--out", required=True, help="folder that holds the tables")
    t.add_argument("--name", default="contrasts", choices=["activity", "contrasts", "gene_weights"])
    t.add_argument("--condition", default=None, help="one label or a comma-separated list")
    t.add_argument("--compartment", default=None, help="one label or a comma-separated list")
    t.add_argument("--gene-set", default=None, help="one name or a comma-separated list")
    t.add_argument("--active-only", action="store_true", help="keep active gene sets only")
    t.add_argument("--sort-by", default=None, help="column to sort by (default: |effect|, |weight| or q_L1)")
    t.add_argument("--top", type=int, default=20, help="number of rows to show")
    return p


def run(args) -> str:
    from . import api

    if args.cmd == "describe":
        return api.describe(args.data, args.gmt, args.condition_key, args.compartment_key, args.donor_key)
    if args.cmd == "score":
        return api.score(args.data, args.gmt, args.out, args.compartment_key,
                         progress=lambda line: print(line, flush=True), profile=args.profile,
                         condition_key=args.condition_key, donor_key=args.donor_key)
    if args.cmd == "contrast":
        return api.contrast(args.data, args.out, args.condition_key, args.reference, args.donor_key)
    if args.cmd == "table":
        return api.table(args.out, args.name, args.condition, args.compartment, args.gene_set, args.active_only,
                         args.sort_by, args.top)
    raise ValueError(f"unknown command {args.cmd}")


def main(argv=None) -> int:
    warnings.filterwarnings("ignore")
    args = _parser().parse_args(argv)
    try:
        print(run(args), flush=True)
        return 0
    except Exception as exc:  # one readable line for the agent; the traceback goes to a file
        out = getattr(args, "out", None)
        where = ""
        if out:
            try:
                Path(out).mkdir(parents=True, exist_ok=True)
                (Path(out) / "error.log").write_text(traceback.format_exc())
                where = f" (traceback in {Path(out) / 'error.log'})"
            except OSError:
                pass
        print(f"ERROR: {type(exc).__name__}: {exc}{where}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
