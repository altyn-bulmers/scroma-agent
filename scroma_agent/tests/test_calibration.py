"""Protected batch correction and the calibrated contrast (calibration.py), on small synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from conftest import needs_scroma, write_gmt
from scroma_agent import api, calibration, core, guidance, settings


# ---------------------------------------------------------------- arithmetic, no scroma needed

def test_loo_l1_matches_direct_eigenvalues():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(15, 300))
    Y[4] *= 8  # one gene that dominates the first component
    Y -= Y.mean(axis=1, keepdims=True)
    G = Y @ Y.T
    direct = []
    for i in range(15):
        Gi = np.delete(np.delete(G, i, 0), i, 1)
        direct.append(np.linalg.eigvalsh(Gi)[-1] / np.trace(Gi))
    assert np.allclose(calibration.loo_l1(G), direct, rtol=1e-8)
    assert list(calibration.loo_outliers(G)) == [4]


def test_bh_matches_scipy():
    from scipy.stats import false_discovery_control

    p = np.array([0.001, 0.2, 0.03, np.nan, 0.04, 0.9])
    q = calibration.bh(p)
    ok = np.isfinite(p)
    assert np.allclose(q[ok], false_discovery_control(p[ok])) and np.isnan(q[3])


def test_empirical_p_is_centred_on_the_null():
    null = np.random.default_rng(0).normal(-1.0, 0.1, size=999)
    assert calibration.empirical_p(-1.0, null) > 0.9          # moves like random genes
    assert calibration.empirical_p(0.0, null) == pytest.approx(1 / 1000)  # far from the shifted null
    assert np.isnan(calibration.empirical_p(np.nan, null))


def test_size_bins():
    reps, of = calibration.size_bins([10, 10, 11, 30, 33, 100], 1.0)
    assert reps == [10, 11, 30, 33, 100] and of[33] == 3
    reps, of = calibration.size_bins([10, 11, 30, 33, 100], 1.15)
    assert len(reps) == 3 and of[10] == of[11] == 0 and of[30] == of[33] == 1 and of[100] == 2


def test_null_effects_equal_core_contrast_on_the_random_scores(world):
    """The group statistics give the same within-donor effects as core.contrast on per-cell scores."""
    adata = world["adata"]
    mask = (adata.obs.compartment == "A").to_numpy()
    sub = adata[mask]
    stats = calibration.random_set_stats(sub.X, {"S12": 12, "S25": 25}, sub.obs.condition, sub.obs.donor,
                                         n_random=6, seed=1, seed_key="A", min_cells=10, return_scores=True)
    effects = calibration.null_effects(stats, "reference", 10)
    for b in range(len(stats["sizes"])):
        S = pd.DataFrame(stats["scores"][b].T, index=sub.obs_names, columns=[f"r{i}" for i in range(6)])
        con = core.contrast({"A": S}, sub.obs, "condition", "reference", "donor")
        for c in ("C1", "C2"):
            want = con[con.condition == c].set_index("gene_set").loc[S.columns, "effect"].to_numpy()
            assert np.allclose(effects[c][b], want, atol=1e-5)


def test_draws_do_not_depend_on_workers(world):
    adata = world["adata"]
    sub = adata[(adata.obs.compartment == "B").to_numpy()]
    args = (sub.X, {"S": 20}, sub.obs.condition, sub.obs.donor)
    one = calibration.random_set_stats(*args, n_random=8, seed=2, seed_key="B", n_workers=1)
    two = calibration.random_set_stats(*args, n_random=8, seed=2, seed_key="B", n_workers=3)
    assert np.array_equal(one["mean"], two["mean"]) and np.array_equal(one["var"], two["var"])


def test_defaults_are_those_of_the_first_round():
    assert settings.score_kwargs("v1") == {"batch_key": None, "iters": 100, "min_cell_frac": 0.05}
    assert settings.score_kwargs() == settings.score_kwargs(settings.DEFAULT_PROFILE)
    assert settings.method_name(None) == "ROMA"
    assert settings.method_name("donor") == "BatchAwareROMA (residualized on 'donor')"
    assert guidance.method_text("donor") == "correction for the 'donor' label within each gene set (residualization)"
    assert guidance.method_text(None) == "no batch correction"
    v2 = settings.score_kwargs("v2")
    assert v2["protect_key"] and v2["calibration"]["n_random"] >= 1000
    v2["calibration"]["n_random"] = 1
    assert settings.score_kwargs("v2")["calibration"]["n_random"] >= 1000  # a copy, not the settings


def _contrast_table():
    rows = []
    for gs, e, q, agree in (("A", 0.8, 0.01, 0.9), ("B", 0.5, 0.2, 0.9), ("C", -0.4, 0.02, 0.8), ("D", 0.3, 0.01, 0.3)):
        rows.append({"condition": "C1", "compartment": "K", "gene_set": gs, "n_cond": 100, "n_ref": 300, "effect": e,
                     "effect_D1": e, "effect_D2": e * 0.8, "n_donors_same_sign": 2, "p_contrast": q / 2,
                     "q_contrast": q, "genes_agree": agree})
    return pd.DataFrame(rows)


def test_annotate_v2_rule_and_v1_default():
    con = _contrast_table()
    base = dict(max_q=0.05, min_effect=0.0, min_donors=2, min_donor_effect=0.0, min_genes_agree=0.5, top_only=False,
                top_k=None)   # explicit, so that the test does not depend on the tuned settings.RULE_V2
    v2 = api.annotate(con, rule="v2", **base)
    assert list(v2.loc[v2.meets_rule, "gene_set"]) == ["A", "C"]  # B: q too large; D: genes_agree too small
    assert list(api.annotate(con, rule="v2", **dict(base, top_only=True)).query("meets_rule").gene_set) == ["A"]
    assert list(api.annotate(con, rule="v2", **dict(base, top_k=1)).query("meets_rule").gene_set) == ["A"]
    assert list(api.annotate(con, rule="v2", **dict(base, top_k=3)).query("meets_rule").gene_set) == ["A", "C"]
    assert list(api.annotate(con, rule="v2", **dict(base, max_q=0.3, min_genes_agree=0.2)).query("meets_rule").gene_set) \
        == ["A", "B", "C", "D"]
    assert api.annotate(con, rule="v2")["meets_rule"].dtype == bool   # the defaults of settings.RULE_V2 apply
    v1 = api.annotate(con.drop(columns=["p_contrast", "q_contrast"]))
    assert v1["meets_rule"].sum() <= 1  # rule v1: at most the top set
    with pytest.raises(ValueError):
        api.annotate(con.drop(columns=["q_contrast"]), rule="v2")
    with pytest.raises(ValueError):
        api.annotate(con, rule="v1", max_q=0.1)


# ---------------------------------------------------------------- with scroma

def _kept_gene_lists(adata, comp, sets, min_cell_frac):
    """scroma's subsetlist of every set: the set's genes among the compartment's kept genes, in GMT order."""
    sub = adata[(adata.obs.compartment == comp).to_numpy()]
    X = sub.X.tocsr()
    keep = np.asarray((X > 0).sum(axis=0)).ravel() / sub.n_obs >= min_cell_frac
    genes = np.asarray(adata.var_names)[keep]
    pos = {g: i for i, g in enumerate(genes)}
    lists = {name: [pos[g] for g in gl if g in pos] for name, gl in sets.items()}
    return sub, X[:, keep], {k: v for k, v in lists.items() if len(v) >= settings.MIN_GENES}


@pytest.mark.parametrize("batch", [None, "donor"])
def test_fast_path_reproduces_scroma_scores(world, batch):
    """Scoring the tested sets with calibration's path gives scroma's per-cell scores."""
    needs_scroma()
    res = core.score_compartments(world["adata"], "compartment", world["gmt"], iters=5, min_cell_frac=0.01,
                                  batch_key=batch, protect_key="condition" if batch else None)
    for comp in ("A", "B"):
        sub, Xk, lists = _kept_gene_lists(world["adata"], comp, world["sets"], 0.01)
        kwargs = {"bio_labels": sub.obs.condition.astype(str).to_numpy()} if batch else {}
        prep = calibration.Prepared(Xk, sub.obs[batch].astype(str).to_numpy() if batch else None, "residualized",
                                    kwargs)
        names = sorted(lists)
        # BatchAwareROMA prunes tested sets by leave-one-out alone; ROMA also needs a gene to be an outlier in
        # several sets (Fisher test), which no gene of this world is, so it keeps every gene
        fast = calibration.score_gene_lists(prep, [lists[n] for n in names], loocv=batch is not None)
        for name, s in zip(names, fast):
            r = np.corrcoef(s, res.scores[comp][name].to_numpy())[0, 1]
            assert r > 0.999, (batch, comp, name, r)


def _spy(monkeypatch):
    import scroma

    calls = []
    original = scroma.BatchAwareROMA.compute

    def compute(self, *args, **kwargs):
        calls.append({"kwargs": dict(kwargs), "obs": list(self.adata.obs.columns)})
        return original(self, *args, **kwargs)

    monkeypatch.setattr(scroma.BatchAwareROMA, "compute", compute)
    return calls


def test_default_batch_call_is_unchanged(world, monkeypatch):
    needs_scroma()
    calls = _spy(monkeypatch)
    res = core.score_compartments(world["adata"], "compartment", world["gmt"], batch_key="donor", iters=0,
                                  min_cell_frac=0.01, compartments=["A"])
    kw = calls[0]["kwargs"]
    assert kw["batch_method"] == "residualized" and kw["cell_type_key"] is None and kw["batch_method_kwargs"] is None
    assert calls[0]["obs"] == ["donor"]
    assert res.info["method"] == "BatchAwareROMA (residualized on 'donor')" and "protection" not in res.info
    assert res.null == {}


def test_protect_key_is_passed_through(world, monkeypatch):
    needs_scroma()
    calls = _spy(monkeypatch)
    res = core.score_compartments(world["adata"], "compartment", world["gmt"], batch_key="donor", iters=0,
                                  min_cell_frac=0.01, compartments=["A"], protect_key="condition")
    assert calls[0]["kwargs"]["cell_type_key"] == "condition" and calls[0]["obs"] == ["donor", "condition"]
    assert res.info["protection"]["protected"] is True and "protecting 'condition'" in res.info["method"]
    res = core.score_compartments(world["adata"], "compartment", world["gmt"], batch_key="donor", iters=0,
                                  min_cell_frac=0.01, compartments=["A"], protect_key="condition",
                                  batch_method="combat")
    assert calls[1]["kwargs"]["batch_method"] == "combat" and calls[1]["kwargs"]["cell_type_key"] == "condition"
    assert res.info["protection"]["protected"] is False and "cannot protect" in res.info["protection"]["note"]


def _depth_world(seed=0, n_ref=240, n_cond=120):
    """One compartment, 3 donors, reference and C1-C3. Sparse counts, random gene sets without structure. C1 loses depth (each count kept with
    probability 0.5) and SET_UP is raised in C1 before the thinning; C2 and C3 do not differ from reference."""
    import anndata as ad

    rng = np.random.default_rng(seed)
    n_genes = 1500
    genes = [f"G{i:04d}" for i in range(n_genes)]
    sizes = [12, 15, 18, 20, 24, 28, 32, 40] * 3
    order = rng.permutation(np.arange(100, n_genes))
    sets, start = {}, 0
    for k, s in enumerate(sizes):
        sets[f"SET_{k:02d}"] = [genes[i] for i in order[start:start + s]]
        start += s
    sets["SET_UP"] = genes[:25]
    rows = []
    for donor in ("D1", "D2", "D3"):
        for cond, n in (("reference", n_ref), ("C1", n_cond), ("C2", n_cond), ("C3", n_cond)):
            rows += [("A", donor, cond)] * n
    obs = pd.DataFrame(rows, columns=["compartment", "donor", "condition"])
    n = len(obs)
    base = rng.lognormal(-1.0, 1.2, size=n_genes)
    mu = np.tile(base, (n, 1)) * rng.lognormal(0, 0.25, size=n)[:, None]
    donor_shift = {"D1": 1.0, "D2": 1.15, "D3": 0.9}
    mu *= obs.donor.map(donor_shift).to_numpy()[:, None]
    c1 = (obs.condition == "C1").to_numpy()
    mu[np.ix_(c1, np.arange(25))] *= 2.5
    counts = rng.poisson(mu)
    counts[c1] = rng.binomial(counts[c1], 0.5)
    X = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1) * 1e4).astype(np.float32)
    obs.index = [f"cell{i + 1:05d}" for i in range(n)]
    for col in obs.columns:
        obs[col] = pd.Categorical(obs[col])
    return ad.AnnData(X=sparse.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes)), sets


@pytest.fixture(scope="module")
def depth_result(tmp_path_factory):
    needs_scroma()
    adata, sets = _depth_world()
    gmt = write_gmt(sets, tmp_path_factory.mktemp("depth") / "sets.gmt")
    cal = {"n_random": 1000, "size_bin_ratio": 1.0, "loocv": True, "seed": 0, "condition_key": "condition",
           "donor_key": "donor"}
    res = core.score_compartments(adata, "compartment", gmt, iters=5, min_cell_frac=0.01, calibration=cal)
    con = core.contrast(res.scores, adata.obs, "condition", "reference", "donor")
    con = core.add_calibrated_contrast(con, res.null, "reference")
    return res, con


def test_calibrated_contrast_absorbs_a_global_shift(depth_result):
    res, con = depth_result
    assert list(con.columns[:10]) == ["condition", "compartment", "gene_set", "n_cond", "n_ref", "effect", "effect_D1",
                                      "effect_D2", "effect_D3", "n_donors_same_sign"]
    assert list(con.columns[10:]) == ["p_contrast", "q_contrast"]
    centres = calibration.null_centres(res.null, "reference", 10).groupby("condition")["null_median"].median()
    assert abs(centres["C1"]) > 0.15 and abs(centres["C1"]) > 2 * max(abs(centres["C2"]), abs(centres["C3"]))
    c1 = con[(con.condition == "C1") & (con.gene_set != "SET_UP")]
    assert (np.sign(c1.effect) == np.sign(centres["C1"])).mean() > 0.75   # the shift moves most sets ...
    assert (c1.p_contrast < 0.05).mean() <= 0.2                          # ... but not more than random genes
    up = con[(con.condition == "C1") & (con.gene_set == "SET_UP")].iloc[0]
    assert up.p_contrast <= 0.01 and up.q_contrast <= 0.05


def test_calibrated_p_is_uniform_without_effects(depth_result):
    _, con = depth_result
    p = con[con.condition.isin(["C2", "C3"])].p_contrast
    assert p.notna().all() and len(p) >= 40
    assert 0.3 < p.mean() < 0.7 and (p < 0.05).mean() <= 0.15
    assert (con[con.condition.isin(["C2", "C3"])].q_contrast > 0.05).all()


def test_score_and_contrast_steps_with_profile_v2(world, tmp_path, monkeypatch):
    """The score step writes the random-set statistics; the contrast step reads them back."""
    needs_scroma()
    monkeypatch.setitem(settings.PROFILES, "v2", dict(settings.CALIBRATED, iters=10, min_cell_frac=0.01,
                                                      calibration=dict(settings.CALIBRATED["calibration"],
                                                                       n_random=100)))
    out = tmp_path / "out"
    text = api.score(world["data"], world["gmt"], out, profile="v2")
    kw = settings.CALIBRATED
    assert "random gene sets" in text
    assert settings.method_name(kw["batch_key"], kw["batch_method"], kw["protect_key"] if kw["batch_key"] else None) in text
    assert sorted(p.name for p in out.glob("random_sets_*.npz")) == ["random_sets_A.npz", "random_sets_B.npz"]
    assert sum(p.stat().st_size for p in out.glob("random_sets_*.npz")) < 5e6
    text = api.contrast(world["data"], out)
    con = pd.read_csv(out / "contrasts.tsv", sep="\t")
    assert {"p_contrast", "q_contrast", "genes_agree"} <= set(con.columns)
    assert "meet the rule" in text
    up = con.query("condition == 'C1' and compartment == 'A' and gene_set == 'SET_UP'").iloc[0]
    assert up.p_contrast <= 0.02
    with pytest.raises(ValueError):
        api.contrast(world["data"], out, donor_key="condition")
    head = api.table(out, sort_by="q_contrast", top_n=3)
    assert "sorted by q_contrast" in head
