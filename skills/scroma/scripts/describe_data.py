"""Summarise the data before scoring (step 1 of SKILL.md).

Usage: python describe_data.py --data DATA.h5ad [--gmt GENESETS.gmt]
Prints cells, genes, obs labels and cell counts per condition, compartment and donor; writes nothing.
Part of the scroma skill; see ../SKILL.md. Needs the scroma_agent package and scroma.
"""
import sys


def main() -> int:
    try:
        from scroma_agent import cli
    except ImportError as exc:
        print(f"ERROR: cannot import scroma_agent ({exc}). Install it: pip install "
              "git+https://github.com/altyn-bulmers/scroma-agent", file=sys.stderr)
        return 1
    return cli.main(["describe", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
