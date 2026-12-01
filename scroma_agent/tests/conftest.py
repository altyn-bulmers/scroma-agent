"""Small synthetic data sets for the scroma_agent tests (no real data).

make_world() builds counts for 2 compartments x 3 donors x {reference, C1, C2}, with a few
gene sets that vary together, SET_UP raised in C1 cells of compartment A and SET_DOWN
lowered in C2 cells of both compartments. X is log1p of counts per 10k.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.environ.setdefault("SCROMA_MAX_WORKERS", "2")


def make_world(n_per_group: int = 40, seed: int = 0):
    import anndata as ad
    from scipy import sparse

    rng = np.random.default_rng(seed)
    n_genes = 420
    genes = [f"G{i:04d}" for i in range(n_genes)]
    sets = {f"SET_{k:02d}": genes[k * 20:(k + 1) * 20] for k in range(12)}
    sets["SET_UP"] = genes[240:270]
    sets["SET_DOWN"] = genes[270:300]
    sets["SET_SMALL"] = genes[300:305]  # too small to score
    rows = []
    for comp in ("A", "B"):
        for donor in ("D1", "D2", "D3"):
            for cond, n in (("reference", 2 * n_per_group), ("C1", n_per_group), ("C2", n_per_group)):
                rows += [(comp, donor, cond)] * n
    obs = pd.DataFrame(rows, columns=["compartment", "donor", "condition"])
    n = len(obs)
    base = rng.gamma(2.0, 1.5, size=n_genes) + 0.2
    mu = np.tile(base, (n, 1))
    for k in range(6):  # coordinated variation in six sets
        mu[:, k * 20:(k + 1) * 20] *= np.exp(rng.normal(0, 0.5, size=n))[:, None]
    for k in (240, 270):  # some cell-to-cell variation in the raised and lowered sets as well
        mu[:, k:k + 30] *= np.exp(rng.normal(0, 0.3, size=n))[:, None]
    up = ((obs.condition == "C1") & (obs.compartment == "A")).to_numpy()
    mu[np.ix_(up, np.arange(240, 270))] *= 2.5
    down = (obs.condition == "C2").to_numpy()
    mu[np.ix_(down, np.arange(270, 300))] /= 2.5
    lib = rng.lognormal(0, 0.2, size=n)
    counts = rng.poisson(mu * lib[:, None] * 3).astype(np.int32)
    X = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4).astype(np.float32)
    obs.index = [f"cell{i + 1:05d}" for i in range(n)]
    for col in obs.columns:
        obs[col] = pd.Categorical(obs[col])
    adata = ad.AnnData(X=sparse.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))
    adata.layers["counts"] = sparse.csr_matrix(counts)
    return adata, sets


def write_gmt(sets: dict, path: Path) -> Path:
    path.write_text("".join(f"{name}\tna\t" + "\t".join(g) + "\n" for name, g in sets.items()))
    return path


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("world")
    adata, sets = make_world()
    adata.write_h5ad(folder / "data.h5ad")
    write_gmt(sets, folder / "genesets.gmt")
    return {"folder": folder, "data": folder / "data.h5ad", "gmt": folder / "genesets.gmt", "adata": adata,
            "sets": sets}


def needs_scroma():
    return pytest.importorskip("scroma", reason="scroma is not installed")
