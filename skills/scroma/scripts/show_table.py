"""Filter, sort and show rows of a result table (step 4 of SKILL.md).

Usage: python show_table.py --out OUT [--name contrasts|activity|gene_weights] [--condition C] [--compartment K] [--gene-set S] [--active-only] [--sort-by COLUMN] [--top 20]
Prints the selected rows; writes nothing.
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
    return cli.main(["table", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
