"""scROMA settings used by the skill's scripts and the MCP server.

guidance.md quotes these values through placeholders, so the text cannot drift from the code.
"""

# Profile v1: plain scoring. batch_key=None runs scroma.ROMA; a column name runs scroma.BatchAwareROMA
# (residualized) with that column as the batch. With 100 iterations the smallest empirical p-value is 1/101.
RECOMMENDED = {
    "batch_key": None,
    "iters": 100,
    "min_cell_frac": 0.05,
}

# Profile v2, the default: scoring for the calibrated contrast. The donor is residualized inside each gene set
# while the condition column given as --condition-key is protected, and random gene sets are scored for the
# calibration. Genes are those detected in >= 5% of a compartment's cells. The batch methods of scroma that protect
# a label are residualized, harmony and harmonylike.
CALIBRATED = {
    "batch_key": "donor",
    "batch_method": "residualized",
    "batch_method_kwargs": None,
    "protect_key": "condition",
    "iters": 100,
    "min_cell_frac": 0.05,
    "calibration": {
        "n_random": 1000,        # random gene sets per size bin; the smallest p is 1/(n_random + 1)
        "size_bin_ratio": 1.1,   # sizes within a factor 1.1 share their random sets (1.0: one bin per size,
                                 # about three times slower)
        "loocv": True,           # prune random sets by leave-one-out, as scroma prunes its random sets
        "seed": 0,
    },
}
PROFILES = {"v1": RECOMMENDED, "v2": CALIBRATED}
# The scripts score with v2 by default; v1 stays available with --profile v1.
DEFAULT_PROFILE = "v2"

# Decision rule with the calibrated contrast (api.annotate(rule="v2")), tuned on synthetic data with known answers.
RULE_V2 = {
    "max_q": 0.05,              # q_contrast at most this
    "min_effect": 0.0,          # |effect| at least this
    "min_donors": 2,            # donors with data, all agreeing in sign with effect
    "min_donor_effect": 0.0,    # |effect| in each donor with data at least this
    "min_genes_agree": 0.5,     # genes_agree at least this
    "top_only": False,          # only the set with the largest |effect| of its condition and compartment
    "top_k": 1,                 # an integer: |effect| ranks within the top top_k of its condition and compartment
}
Q_CONTRAST = RULE_V2["max_q"]

# Fixed definitions of the tables.
Q_THRESHOLD = 0.05
MIN_CELLS_CONTRAST = 10
MIN_GENES = 10  # scroma's min_n_genes

# Decision rule of profile v1 (effects are standardised mean differences): the top set of a condition and compartment, if it stands out and is consistent in every donor.
MIN_EFFECT = 0.3
MIN_EFFECT_SMALL = 0.5      # when the condition has fewer than SMALL_GROUP cells in the compartment
SMALL_GROUP = 60
MIN_DONOR_EFFECT = 0.1
STANDOUT_RATIO = 5          # an inactive set qualifies when |effect| >= this many times the median |effect|
MIN_GENES_AGREE = 0.65      # share of the set's scored genes whose mean shift has the sign of the effect

DEFAULT_MAX_WORKERS = 10

# Measured time of the score step for 7,000 cells with 10 workers, quoted in guidance.md: scoring and the random
# sets of the calibrated contrast.
MINUTES_PER_7000_CELLS = "12"

# One call of the score step starts no new compartment after this many minutes, so that it ends before a
# typical command time limit; calling it again continues with the rest.
SCORE_BUDGET_MINUTES = 75.0


def score_kwargs(profile: str | None = None) -> dict:
    """Keyword arguments for core.score_compartments: v1 (plain scoring) or v2, the
    default (protected batch correction and random sets for the calibrated contrast)."""
    import copy

    name = DEFAULT_PROFILE if profile is None else profile
    if name not in PROFILES:
        raise ValueError(f"unknown settings profile '{name}'; choose one of {', '.join(PROFILES)}")
    return copy.deepcopy(PROFILES[name])


def method_name(batch_key=None, batch_method="residualized", protect_key=None) -> str:
    if batch_key is None:
        return "ROMA"
    if protect_key is None:
        return f"BatchAwareROMA ({batch_method} on '{batch_key}')"
    from .calibration import PROTECTING

    how = f"protecting '{protect_key}'" if batch_method in PROTECTING else f"'{protect_key}' not protected"
    return f"BatchAwareROMA ({batch_method} on '{batch_key}', {how})"
