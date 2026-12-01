"""Compare each condition with the reference per compartment and donor (step 3 of SKILL.md).

Usage: python contrast_conditions.py --data DATA.h5ad --out OUT [--reference reference] [--condition-key condition] [--donor-key donor]
Reads the cell scores in OUT and writes contrasts.tsv to OUT.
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
    return cli.main(["contrast", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
