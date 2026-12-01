"""Score every gene set in every compartment with scROMA (step 2 of SKILL.md).

Usage: python score_pathways.py --data DATA.h5ad --gmt GENESETS.gmt --out OUT [--compartment-key compartment]
Writes activity.tsv, cell_scores_<compartment>.parquet, gene_weights.tsv and run_info.json to OUT.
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
    return cli.main(["score", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
