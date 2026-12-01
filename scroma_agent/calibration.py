"""Random gene sets for the calibrated contrast.

scroma keeps no per-cell scores for its random gene sets, so this module scores random
sets itself, with the same steps as scroma:

1. ROMA's centring of the compartment matrix: each gene over the cells, then each cell over the kept genes.
2. The batch method of scoring, applied by scroma's own class (scroma.batch.pca_improved.
   get_batch_aware_pca), with the same keyword arguments, including the protected labels. The
   residualized, centered and combat methods correct each gene on its own, so the whole matrix is
   corrected once and a random set takes its rows ("fast path"). The other methods are fitted once per
   random set, as scroma fits them ("per-set path", much slower).
3. Leave-one-out pruning, as for scroma's random sets: a gene is removed when leaving it out moves the
   share of energy of the first component by more than 3 standard deviations of the leave-one-out values.
4. The per-cell score is the first right singular vector of the set's rows, oriented by the rule of
   core._orient (positive correlation with the mean z-score of the set's genes) and standardised.

The random sets of all sizes in one draw are nested prefixes of one random order of the kept genes, so a
draw needs one Gram matrix. Each random set's scores are reduced to their mean and variance in each
condition-and-donor group, which is all that the within-donor contrast needs.
"""
from __future__ import annotations

import json
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import linalg, sparse

GENEWISE = {"residualized", "centered", "combat"}   # methods that correct each gene on its own
PROTECTING = {"residualized", "harmony", "harmonylike"}  # methods to which scroma passes bio_labels
LOO_Z = 3.0


# ---------------------------------------------------------------- preparation

class Prepared:
    """One compartment's matrices for scoring random sets.

    Y: genes x cells, float64, the matrix whose rows a set's SVD uses (centred, and corrected when the
    method is gene-wise). X32: the centred, uncorrected float32 matrix (per-set path only). Xcsc, mu, sd:
    the log-normalised values and their gene means and SDs, for the orientation rule.
    """

    def __init__(self, Xk, batch_labels=None, method="residualized", method_kwargs=None, chunk=1000):
        Xk = sparse.csr_matrix(Xk, dtype=np.float32)
        self.n_cells, self.n_genes = Xk.shape
        self.Xcsc = Xk.tocsc()
        self.mu = np.asarray(Xk.mean(axis=0), dtype=float).ravel()
        self.sd = np.sqrt(np.maximum(np.asarray(Xk.multiply(Xk).mean(axis=0), dtype=float).ravel() - self.mu ** 2, 0))
        self.batch_labels = None if batch_labels is None else np.asarray(batch_labels)
        self.method = method
        self.kwargs = dict(method_kwargs or {})
        # ROMA's centring, in float32 as scroma does it on the scored AnnData's X
        X = Xk.toarray().T
        X = X - np.mean(X, axis=1, keepdims=True)
        X = X - np.mean(X, axis=0, keepdims=True)
        self.has_batches = self.batch_labels is not None
        self.genewise = (not self.has_batches) or method in GENEWISE
        self.X32 = None
        if not self.has_batches:
            self.Y = X.astype(np.float64)
        elif self.genewise:
            self.Y = np.empty(X.shape, dtype=np.float64)
            for start in range(0, X.shape[0], chunk):
                self.Y[start:start + chunk] = self._corrected(X[start:start + chunk])
        else:
            self.Y = None
            self.X32 = X

    def _corrected(self, X):
        """The matrix scroma's class decomposes for these rows (its _corrected_data)."""
        import warnings

        from scroma.batch.pca_improved import get_batch_aware_pca

        pca = get_batch_aware_pca(method=self.method, n_components=2, **self.kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pca.fit(X, self.batch_labels)
        return pca._corrected_data


# ---------------------------------------------------------------- leave-one-out

def loo_l1(G: np.ndarray, iters: int = 64) -> np.ndarray:
    """Share of energy of the first component with each gene left out, from the Gram matrix G = Y Y^T.

    The top eigenvalue of G without row and column i is the largest root of
    sum_j V_ij^2 / (lambda_j - mu) = 0, which lies between the two largest eigenvalues of G. It is found by
    bisection for all genes at once. The energy without gene i is trace(G) - G_ii.
    """
    k = G.shape[0]
    lam, V = np.linalg.eigh(G)
    W = V ** 2
    lo = np.full(k, lam[-2])
    hi = np.full(k, lam[-1])
    if lam[-1] - lam[-2] > 1e-12 * max(abs(lam[-1]), 1e-300):
        with np.errstate(divide="ignore", invalid="ignore"):
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                f = (W / (lam[None, :] - mid[:, None])).sum(axis=1)
                below = f < 0  # f increases with mu, so the root lies above mid
                lo = np.where(below, mid, lo)
                hi = np.where(below, hi, mid)
    mu = 0.5 * (lo + hi)
    total = np.trace(G) - np.diag(G)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, mu / total, np.nan)


def loo_outliers(G: np.ndarray) -> np.ndarray:
    """Indices of the genes whose leave-one-out share of energy lies more than 3 SD from the mean."""
    if G.shape[0] < 3:
        return np.array([], dtype=int)
    l1 = loo_l1(G)
    sd = np.std(l1)
    if not np.isfinite(sd) or sd == 0:
        return np.array([], dtype=int)
    return np.where(np.abs((l1 - np.mean(l1)) / sd) > LOO_Z)[0]


def _top_vector(G: np.ndarray) -> np.ndarray:
    k = G.shape[0]
    _, v = linalg.eigh(G, subset_by_index=[k - 1, k - 1])
    return v[:, 0]


# ---------------------------------------------------------------- scores of one draw

def _raw_scores_fast(prep: Prepared, idx: np.ndarray, sizes, loocv: bool):
    """Unoriented first components of the prefixes idx[:s] for s in sizes. Returns (V: B x cells, M: k x B)."""
    Ys = prep.Y[idx]
    G = Ys @ Ys.T
    k, B = len(idx), len(sizes)
    U = np.zeros((k, B))
    M = np.zeros((k, B))
    for b, s in enumerate(sizes):
        keep = np.arange(s)
        if loocv:
            out = loo_outliers(G[:s, :s])
            if out.size:
                keep = np.delete(keep, out)
        U[keep, b] = _top_vector(G[np.ix_(keep, keep)])
        M[keep, b] = 1.0
    return U.T @ Ys, M


def _raw_scores_per_set(prep: Prepared, idx: np.ndarray, sizes, loocv: bool, roma):
    """As _raw_scores_fast, fitting scroma's class on every random set (methods that are not gene-wise)."""
    import warnings

    from scroma.batch.pca_improved import get_batch_aware_pca
    from sklearn.decomposition import TruncatedSVD

    k, B = len(idx), len(sizes)
    V = np.zeros((B, prep.n_cells))
    M = np.zeros((k, B))
    for b, s in enumerate(sizes):
        X = prep.X32[idx[:s]]
        keep = np.arange(s)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if loocv:
                out, _ = roma._loocv_outliers(X, prep.batch_labels, prep.method, **prep.kwargs)
                keep = np.delete(keep, out)
            try:
                pca = get_batch_aware_pca(method=prep.method, n_components=2, **prep.kwargs)
                pca.fit(X[keep], prep.batch_labels)
            except Exception:  # scroma falls back to a plain SVD in the same way
                pca = TruncatedSVD(n_components=2, random_state=42).fit(X[keep])
        V[b] = pca.components_[0]
        M[keep, b] = 1.0
    return V, M


def oriented_scores(prep: Prepared, idx: np.ndarray, V: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Orient each row of V by core._orient's rule and standardise it. M marks the genes each row uses."""
    sd = prep.sd[idx]
    ok = sd > 0
    Mok = M * ok[:, None]
    n_ok = Mok.sum(axis=0)
    Wm = Mok / np.where(ok, sd, 1)[:, None] / np.maximum(n_ok, 1)
    mz = (np.asarray(prep.Xcsc[:, idx] @ Wm) - (prep.mu[idx] @ Wm)[None, :]).T   # B x cells
    Vc = V - V.mean(axis=1, keepdims=True)
    Mc = mz - mz.mean(axis=1, keepdims=True)
    num = (Vc * Mc).sum(axis=1)
    den = np.sqrt((Vc ** 2).sum(axis=1) * (Mc ** 2).sum(axis=1))
    sign = np.where((den > 0) & (num < 0) & (n_ok > 0), -1.0, 1.0)
    S = sign[:, None] * V
    S = S - S.mean(axis=1, keepdims=True)
    s = S.std(axis=1, keepdims=True)
    return np.where(s > 0, S / np.where(s > 0, s, 1), 0.0)


def score_gene_lists(prep: Prepared, gene_idx_lists, loocv: bool = True, roma=None) -> list[np.ndarray]:
    """Oriented, standardised per-cell scores of given gene sets (column indices into the kept genes)."""
    out = []
    for idx in gene_idx_lists:
        idx = np.asarray(idx, dtype=int)
        if prep.genewise:
            V, M = _raw_scores_fast(prep, idx, [len(idx)], loocv)
        else:
            V, M = _raw_scores_per_set(prep, idx, [len(idx)], loocv, roma)
        out.append(oriented_scores(prep, idx, V, M)[0])
    return out


# ---------------------------------------------------------------- the null of one compartment

def size_bins(sizes, ratio: float):
    """Group the tested sizes into bins whose largest size is at most `ratio` times the smallest.

    Returns (representative size of each bin, {size: bin}). ratio <= 1 gives one bin per distinct size.
    The representative size is the rounded geometric mean of the distinct sizes in the bin.
    """
    uniq = sorted(set(int(s) for s in sizes))
    bins, current = [], []
    for s in uniq:
        if current and (ratio <= 1 or s > current[0] * ratio):
            bins.append(current)
            current = []
        current.append(s)
    if current:
        bins.append(current)
    reps = [int(round(float(np.exp(np.mean(np.log(b)))))) for b in bins]
    of = {s: i for i, b in enumerate(bins) for s in b}
    return reps, of


def random_set_stats(Xk, set_sizes: dict, condition, donor, batch_labels=None, method="residualized",
                     method_kwargs=None, n_random=1000, size_bin_ratio=1.0, loocv=True, seed=0, seed_key="",
                     min_cells=10, n_workers=1, return_scores=False):
    """Group means and variances of the scores of size-matched random gene sets in one compartment.

    Xk: cells x kept genes, log-normalised (the matrix scoring used). set_sizes: tested set -> its number of
    genes among the kept genes before leave-one-out pruning (scroma's null size). condition, donor: labels
    of the cells. Random sets are drawn without replacement from the kept genes with
    numpy.random.default_rng([seed, crc32(seed_key)]); the result does not depend on n_workers.
    Returns a dict of arrays (see write_null) and, with return_scores, the per-cell scores (B, R, cells).
    """
    prep = Prepared(Xk, batch_labels, method, method_kwargs)
    names = sorted(set_sizes)
    reps, of = size_bins([set_sizes[n] for n in names], size_bin_ratio)
    reps = [min(s, prep.n_genes) for s in reps]        # ascending, because the bins are
    k_max = reps[-1]
    rng = np.random.default_rng([int(seed), zlib.crc32(str(seed_key).encode())])
    draws = [rng.choice(prep.n_genes, size=k_max, replace=False) for _ in range(int(n_random))]

    condition = np.asarray(condition).astype(str)
    donor = np.asarray(donor).astype(str)
    pairs = sorted(set(zip(condition, donor)))
    counts = {p: int(((condition == p[0]) & (donor == p[1])).sum()) for p in pairs}
    pairs = [p for p in pairs if counts[p] >= min_cells]
    gidx = {p: i for i, p in enumerate(pairs)}
    cell_group = np.array([gidx.get((c, d), -1) for c, d in zip(condition, donor)])
    in_group = cell_group >= 0
    Ind = sparse.csr_matrix((np.ones(in_group.sum()), (np.where(in_group)[0], cell_group[in_group])),
                            shape=(prep.n_cells, max(len(pairs), 1)))
    gn = np.array([counts[p] for p in pairs] or [0], dtype=float)

    roma = None
    if not prep.genewise:
        from scroma import BatchAwareROMA

        roma = BatchAwareROMA()

    def one(idx):
        if prep.genewise:
            V, M = _raw_scores_fast(prep, idx, reps, loocv)
        else:
            V, M = _raw_scores_per_set(prep, idx, reps, loocv, roma)
        S = oriented_scores(prep, idx, V, M)
        sums = np.asarray(Ind.T @ S.T).T            # bins x groups
        sumsq = np.asarray(Ind.T @ (S * S).T).T
        mean = sums / np.maximum(gn, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            var = np.where(gn > 1, (sumsq - gn * mean ** 2) / np.maximum(gn - 1, 1), np.nan)
        n = len(pairs)
        return mean[:, :n], np.maximum(var[:, :n], 0), (S if return_scores else None)

    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=int(n_workers)) as pool:
            results = list(pool.map(one, draws))
    else:
        results = [one(idx) for idx in draws]

    mean = np.stack([r[0] for r in results], axis=1).astype(np.float32)   # bins x random sets x groups
    var = np.stack([r[1] for r in results], axis=1).astype(np.float32)
    stats = {
        "sizes": np.array(reps, dtype=int),
        "set_names": np.array(names, dtype=str),
        "set_bin": np.array([of[int(set_sizes[n])] for n in names], dtype=int),
        "set_size": np.array([int(set_sizes[n]) for n in names], dtype=int),
        "group_condition": np.array([p[0] for p in pairs], dtype=str),
        "group_donor": np.array([p[1] for p in pairs], dtype=str),
        "group_n": np.array([counts[p] for p in pairs], dtype=int),
        "mean": mean,
        "var": var,
        "meta": {"n_random": len(draws), "size_bin_ratio": float(size_bin_ratio), "loocv": bool(loocv),
                 "seed": int(seed), "seed_key": str(seed_key), "min_cells": int(min_cells),
                 "method": method if prep.has_batches else None, "path": "fast" if prep.genewise else "per-set",
                 "n_genes_pool": int(prep.n_genes)},
    }
    if return_scores:
        stats["scores"] = np.stack([r[2] for r in results], axis=1)       # bins x random sets x cells
    return stats


# ---------------------------------------------------------------- effects and p-values

def null_effects(stats: dict, reference: str, min_cells: int) -> dict:
    """Within-donor standardised mean differences of the random sets, as core.contrast computes them.

    Returns {condition: array (bins, random sets)}: the mean over donors of
    (mean in condition - mean in reference) / pooled SD, using donors where both groups have at least
    min_cells cells.
    """
    gc, gd, gn = stats["group_condition"].astype(str), stats["group_donor"].astype(str), stats["group_n"]
    mean, var = stats["mean"].astype(float), stats["var"].astype(float)
    where = {(c, d): i for i, (c, d) in enumerate(zip(gc, gd))}
    out = {}
    for c in sorted(set(gc) - {reference}):
        total = np.zeros(mean.shape[:2])
        n_ok = np.zeros(mean.shape[:2])
        for d in sorted(set(gd)):
            ia, ib = where.get((c, d)), where.get((reference, d))
            if ia is None or ib is None or gn[ia] < min_cells or gn[ib] < min_cells:
                continue
            na, nb = float(gn[ia]), float(gn[ib])
            pooled = np.sqrt(((na - 1) * var[..., ia] + (nb - 1) * var[..., ib]) / (na + nb - 2))
            with np.errstate(divide="ignore", invalid="ignore"):
                e = np.where(pooled > 0, (mean[..., ia] - mean[..., ib]) / pooled, np.nan)
            ok = np.isfinite(e)
            total += np.where(ok, e, 0)
            n_ok += ok
        with np.errstate(invalid="ignore"):
            out[c] = np.where(n_ok > 0, total / np.maximum(n_ok, 1), np.nan)
    return out


def empirical_p(effect: float, null: np.ndarray) -> float:
    """Two-sided empirical p of effect among the random-set effects, around their median.

    p = (1 + #{|null - m| >= |effect - m|}) / (1 + R), m = median of the null. The null is not centred
    at 0 when all genes shift (for example with depth), so distance is taken from its median.
    """
    null = null[np.isfinite(null)]
    if not np.isfinite(effect) or null.size == 0:
        return float("nan")
    m = float(np.median(null))
    d = abs(effect - m)
    return float((1 + np.sum(np.abs(null - m) >= d * (1 - 1e-12))) / (1 + null.size))


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg q-values; NA stays NA and is not counted."""
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv, kind="stable")
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def calibrated_p(con, nulls: dict, reference: str, min_cells: int):
    """p_contrast and q_contrast for each row of a contrasts table.

    nulls: {compartment: stats}. q is Benjamini-Hochberg over the gene sets of each condition and
    compartment. Rows without a null (compartment not calibrated, or a set without a size bin) get NA.
    """
    import pandas as pd

    p = pd.Series(np.nan, index=con.index, dtype=float)
    q = pd.Series(np.nan, index=con.index, dtype=float)
    for comp, block in con.groupby("compartment", sort=False):
        stats = nulls.get(str(comp))
        if stats is None:
            continue
        effects = null_effects(stats, reference, min_cells)
        bin_of = dict(zip(stats["set_names"].astype(str), stats["set_bin"].astype(int)))
        for cond, rows in block.groupby("condition", sort=False):
            null = effects.get(str(cond))
            if null is None:
                continue
            pv = np.array([empirical_p(e, null[bin_of[gs]]) if gs in bin_of else np.nan
                           for gs, e in zip(rows["gene_set"].astype(str), rows["effect"].astype(float))])
            p[rows.index] = pv
            q[rows.index] = bh(pv)
    return p, q


def null_centres(nulls: dict, reference: str, min_cells: int):
    """Median and SD of the random-set effects per condition, compartment and size bin (a diagnostic)."""
    import pandas as pd

    rows = []
    for comp, stats in nulls.items():
        for cond, E in null_effects(stats, reference, min_cells).items():
            for b, size in enumerate(stats["sizes"]):
                e = E[b][np.isfinite(E[b])]
                rows.append({"condition": cond, "compartment": comp, "size": int(size),
                             "null_median": float(np.median(e)) if e.size else np.nan,
                             "null_sd": float(np.std(e)) if e.size else np.nan, "n_random": int(e.size)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- files

ARRAYS = ("sizes", "set_names", "set_bin", "set_size", "group_condition", "group_donor", "group_n", "mean", "var")


def write_null(stats: dict, path, extra_meta: dict | None = None):
    """One .npz per compartment: the arrays of random_set_stats and a JSON 'meta' string."""
    meta = dict(stats["meta"], **(extra_meta or {}))
    with open(path, "wb") as fh:
        np.savez(fh, meta=np.array(json.dumps(meta)), **{k: stats[k] for k in ARRAYS})


def read_null(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        stats = {k: z[k] for k in ARRAYS}
        stats["meta"] = json.loads(str(z["meta"]))
    return stats
