"""core.contrast arithmetic (no scroma needed) and core.score_compartments on synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import needs_scroma
from scroma_agent import core, settings


def _scores_and_obs():
    rng = np.random.default_rng(1)
    rows, values = [], []
    plan = {"D1": (30, 40, 1.0), "D2": (5, 40, 1.0), "D3": (25, 35, 0.6)}  # condition cells, reference cells, shift
    for donor, (n_c, n_r, shift) in plan.items():
        for cond, n, mean in (("C1", n_c, shift), ("reference", n_r, 0.0)):
            rows += [(cond, donor)] * n
            values.append(rng.normal(mean, 1.0, size=n))
    obs = pd.DataFrame(rows, columns=["condition", "donor"], index=[f"c{i}" for i in range(len(rows))])
    obs["compartment"] = "A"
    S = pd.DataFrame({"SET_X": np.concatenate(values)}, index=obs.index)
    return {"A": S}, obs


def test_contrast_matches_hand_computation():
    scores, obs = _scores_and_obs()
    con = core.contrast(scores, obs, "condition", "reference", "donor")
    assert list(con.columns) == core.contrast_columns(["D1", "D2", "D3"])
    row = con.iloc[0]
    v = scores["A"]["SET_X"]
    expected = {}
    for d in ("D1", "D3"):
        a = v[(obs.condition == "C1") & (obs.donor == d)].to_numpy()
        b = v[(obs.condition == "reference") & (obs.donor == d)].to_numpy()
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        expected[d] = (a.mean() - b.mean()) / pooled
    assert row["effect_D1"] == pytest.approx(expected["D1"])
    assert row["effect_D3"] == pytest.approx(expected["D3"])
    assert np.isnan(row["effect_D2"])  # 5 condition cells < MIN_CELLS_CONTRAST
    assert row["effect"] == pytest.approx((expected["D1"] + expected["D3"]) / 2)
    assert row["n_donors_same_sign"] == 2
    assert row["n_cond"] == 60 and row["n_ref"] == 115


def test_contrast_rejects_unknown_reference():
    scores, obs = _scores_and_obs()
    with pytest.raises(ValueError):
        core.contrast(scores, obs, "condition", "control", "donor")


def test_contrast_all_donors_missing_gives_na():
    scores, obs = _scores_and_obs()
    con = core.contrast(scores, obs, "condition", "reference", "donor", min_cells=100)
    assert np.isnan(con["effect"].iloc[0]) and con["n_donors_same_sign"].iloc[0] == 0


@pytest.fixture(scope="module")
def scored(world):
    needs_scroma()
    res = core.score_compartments(world["adata"], "compartment", world["gmt"], iters=30, min_cell_frac=0.01)
    con = core.contrast(res.scores, world["adata"].obs, "condition", "reference", "donor")
    return res, con


def test_score_tables_follow_the_contract(scored, world):
    res, con = scored
    assert list(res.activity.columns) == core.ACTIVITY_COLUMNS
    assert list(res.weights.columns) == core.WEIGHT_COLUMNS
    assert set(res.scores) == {"A", "B"}
    assert res.activity["active"].dtype == bool
    expected_active = (res.activity.q_L1 <= settings.Q_THRESHOLD) | (res.activity.q_median_exp <= settings.Q_THRESHOLD)
    assert (res.activity["active"] == expected_active).all()
    scored_sets = set(world["sets"]) - {"SET_SMALL"}
    for comp, S in res.scores.items():
        cells = world["adata"].obs_names[world["adata"].obs.compartment == comp]
        assert list(S.index) == list(cells)
        assert set(S.columns) == scored_sets
        assert np.allclose(S.mean(), 0, atol=1e-4) and np.allclose(S.std(ddof=0), 1, atol=1e-3)
        assert S.dtypes.eq(np.float32).all()
    assert "SET_SMALL" not in set(res.activity.gene_set)
    assert set(con.columns) == set(core.contrast_columns(["D1", "D2", "D3"]))
    assert len(con) == 2 * 2 * len(scored_sets)  # conditions x compartments x sets


def test_scores_follow_the_expression_of_their_genes(scored, world):
    """The orientation rule: every score correlates positively with the mean z-score of its scored genes."""
    res, _ = scored
    adata = world["adata"]
    for comp, S in res.scores.items():
        sub = adata[S.index]
        X = sub.X.toarray()
        for gs in S.columns:
            genes = res.weights.query("compartment == @comp and gene_set == @gs").gene
            idx = [adata.var_names.get_loc(g) for g in genes]
            Z = X[:, idx]
            Z = (Z - Z.mean(0)) / Z.std(0)
            assert np.corrcoef(S[gs], Z.mean(1))[0, 1] > 0, (comp, gs)


def test_raised_and_lowered_sets_get_their_sign(scored):
    _, con = scored
    up = con.query("condition == 'C1' and compartment == 'A' and gene_set == 'SET_UP'").iloc[0]
    assert up["effect"] > 0.5 and up["n_donors_same_sign"] == 3
    down = con.query("condition == 'C2' and gene_set == 'SET_DOWN'")
    assert (down["effect"] < -0.5).all() and (down["n_donors_same_sign"] == 3).all()
    null = con.query("condition == 'C1' and compartment == 'B' and gene_set == 'SET_UP'").iloc[0]
    assert abs(null["effect"]) < 0.4


def test_weights_are_oriented_and_cover_the_scored_genes(scored):
    res, _ = scored
    for (comp, gs), w in res.weights.groupby(["compartment", "gene_set"]):
        n_genes = res.activity.query("compartment == @comp and gene_set == @gs").n_genes.iloc[0]
        assert len(w) == n_genes
        assert w.weight.is_monotonic_decreasing
    up = res.weights.query("compartment == 'A' and gene_set == 'SET_UP'")
    assert (up.weight > 0).mean() > 0.8


def test_tables_round_trip(scored, tmp_path):
    res, _ = scored
    core.write_score_tables(res, tmp_path)
    back = core.read_scores(tmp_path, list(res.scores))
    for comp in res.scores:
        pd.testing.assert_frame_equal(back[comp], res.scores[comp], check_names=False)
    act = pd.read_csv(tmp_path / "activity.tsv", sep="\t")
    assert list(act.columns) == core.ACTIVITY_COLUMNS and act["active"].dtype == bool


def test_gene_agreement_follows_the_genes(scored, world):
    res, con = scored
    con = core.add_gene_agreement(con, world["adata"], res.scores, res.weights)
    assert list(con.columns)[-1] == "genes_agree"
    up = con.query("condition == 'C1' and compartment == 'A' and gene_set == 'SET_UP'").iloc[0]
    assert up["genes_agree"] > 0.9
    # a set that does not change: about half of its genes move in the direction of its (small) effect
    null = con.query("condition == 'C1' and compartment == 'B' and gene_set == 'SET_UP'").iloc[0]
    assert 0.2 < null["genes_agree"] < 0.8
    flipped = con.copy()
    flipped["effect"] = -flipped["effect"]
    again = core.gene_agreement(world["adata"], flipped, res.scores, res.weights)
    i = up.name
    assert again[i] + con.loc[i, "genes_agree"] <= 1 + 1e-9 and again[i] < 0.1  # genes without a shift count for neither
