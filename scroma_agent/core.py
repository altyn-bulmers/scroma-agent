"""scROMA scoring per compartment and per-donor contrasts.

The skill's scripts and the MCP server compute through these two functions:

- score_compartments() runs scROMA once per compartment, on a copy of that
  compartment's cells, and returns the activity table, the per-cell scores and the gene
  weights. Scores are re-oriented by an explicit rule: each set's score correlates
  positively with the mean z-scored expression of the set's scored genes in those cells.
- contrast() compares each condition with the reference within each compartment and
  donor (standardised mean difference of the scores).
- add_calibrated_contrast() adds p_contrast and q_contrast: the same contrast for random gene
  sets of the same size, scored on the same cells (calibration.py), calibrates each set's effect.
"""
from __future__ import annotations

import contextlib
import multiprocessing
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import settings

# scroma sizes its worker pool with multiprocessing.cpu_count(), which counts the whole
# node and ignores the job's allocation, and every worker gets a pickled copy of the
# data. Cap it here, before scroma is imported. The cap changes no number: scroma seeds
# each random gene set with its own index.
N_WORKERS = max(1, int(os.environ.get("SCROMA_MAX_WORKERS", settings.DEFAULT_MAX_WORKERS)))
multiprocessing.cpu_count = lambda: N_WORKERS

ACTIVITY_COLUMNS = ["compartment", "gene_set", "n_genes", "L1", "median_exp", "q_L1", "q_median_exp", "active"]
WEIGHT_COLUMNS = ["compartment", "gene_set", "gene", "weight"]
MIN_CELLS_SCORE = 30


def contrast_columns(donors) -> list[str]:
    return (["condition", "compartment", "gene_set", "n_cond", "n_ref", "effect"]
            + [f"effect_{d}" for d in donors] + ["n_donors_same_sign"])


def safe_name(value) -> str:
    """File-name form of a compartment label."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def levels(series: pd.Series) -> list[str]:
    """Labels of a column in a stable order: category order if categorical, else sorted."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        present = set(series.astype(str))
        return [str(c) for c in series.cat.categories if str(c) in present]
    return sorted(series.astype(str).unique())


def read_gmt(path) -> dict[str, list[str]]:
    sets = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                sets[parts[0]] = [g for g in parts[2:] if g]
    if not sets:
        raise ValueError(f"no gene sets found in {path}")
    return sets


@contextlib.contextmanager
def stdout_redirected(log_path=None):
    """Send everything written to file descriptor 1 to log_path, or to stderr.

    scroma reports progress with print(), and its worker processes inherit the
    descriptor. Redirecting at the OS level keeps the scripts' output compact and keeps
    the MCP server's stdout free for protocol messages.
    """
    with contextlib.suppress(Exception):
        sys.stdout.flush()
    saved = os.dup(1)
    target = open(log_path, "ab") if log_path else None
    try:
        os.dup2(target.fileno() if target else 2, 1)
        yield
    finally:
        with contextlib.suppress(Exception):
            sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)
        if target:
            target.close()


def import_scroma():
    try:
        import scroma
    except ImportError as exc:
        raise RuntimeError("the scroma package is not importable: install scroma 0.3.4 or later") from exc
    return scroma


THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


@contextlib.contextmanager
def single_threaded_blas():
    """One BLAS thread in this process and in the worker processes it starts.

    scroma runs many SVDs of small matrices (the leave-one-out step of every random gene
    set). Several BLAS threads per process only add overhead there, and with several
    workers they oversubscribe the cores. Workers read these variables when they start.
    """
    from threadpoolctl import threadpool_limits

    saved = {k: os.environ.get(k) for k in THREAD_VARS}
    os.environ.update({k: "1" for k in THREAD_VARS})
    try:
        with threadpool_limits(limits=1):
            yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def looks_like_counts(X, n=2000) -> bool:
    """True when X holds integers with a large maximum, i.e. probably raw counts."""
    data = X.data if sparse.issparse(X) else np.asarray(X).ravel()
    data = data[:n] if data.size > n else data
    return data.size > 0 and bool(np.all(np.mod(data, 1) == 0)) and float(np.max(data)) > 30


@dataclass
class ScoreResult:
    activity: pd.DataFrame                         # ACTIVITY_COLUMNS, one row per compartment and gene set
    scores: dict[str, pd.DataFrame]                # compartment -> cells x gene sets, oriented, standardised
    weights: pd.DataFrame                          # WEIGHT_COLUMNS, oriented gene weights
    info: dict = field(default_factory=dict)       # settings, timing, orientation, skipped sets
    null: dict = field(default_factory=dict)       # compartment -> random-set statistics (calibration.py)


def protection(batch_key, batch_method: str, protect_key, batch_method_kwargs=None) -> dict:
    """Whether scroma protects protect_key from the batch correction.

    BatchAwareROMA.compute turns cell_type_key into batch_method_kwargs['bio_labels'] only for the
    residualized, harmony and harmonylike methods, and only when bio_labels is not given already.
    """
    from .calibration import PROTECTING

    if not batch_key or not protect_key:
        return {"protect_key": protect_key, "protected": False, "note": "no protected label"}
    if "bio_labels" in (batch_method_kwargs or {}):
        return {"protect_key": protect_key, "protected": False,
                "note": "batch_method_kwargs sets bio_labels, which scroma uses instead of protect_key"}
    if batch_method in PROTECTING:
        return {"protect_key": protect_key, "protected": True,
                "note": f"'{protect_key}' passed as cell_type_key; scroma protects it as bio_labels"}
    return {"protect_key": protect_key, "protected": False,
            "note": f"the {batch_method} method cannot protect a label; the correction may remove "
                    f"differences between levels of '{protect_key}'"}


def _orient(pc: np.ndarray, Xk: sparse.csc_matrix, idx: np.ndarray, mu: np.ndarray, sd: np.ndarray):
    """Sign (+1/-1) that makes pc correlate positively with the mean z-score of genes idx, and |r|."""
    ok = idx[sd[idx] > 0]
    if ok.size == 0:
        return 1.0, float("nan")
    Z = (Xk[:, ok].toarray() - mu[ok]) / sd[ok]
    mz = Z.mean(axis=1)
    if np.std(mz) == 0 or np.std(pc) == 0:
        return 1.0, float("nan")
    r = float(np.corrcoef(pc, mz)[0, 1])
    return (-1.0 if r < 0 else 1.0), abs(r)


def score_compartments(adata, compartment_key: str = "compartment", gmt=None, batch_key: str | None = None,
                       iters: int = 100, min_cell_frac: float = 0.01, compartments=None,
                       log_path=None, progress=None, batch_method: str = "residualized",
                       batch_method_kwargs: dict | None = None, protect_key: str | None = None,
                       calibration: dict | None = None) -> ScoreResult:
    """Run scROMA on each compartment separately.

    adata: X log-normalised (log1p of counts per 10k); cells x genes with unique gene names.
    batch_key: None runs scroma.ROMA; an obs column runs scroma.BatchAwareROMA with batch_method
    (default residualized) and batch_method_kwargs.
    protect_key: obs column (e.g. the condition) passed as cell_type_key when batch_key is set, so that
    the residualized, harmony and harmonylike methods protect it; info["protection"] says whether it was.
    iters: random gene sets per null size. min_cell_frac: keep genes detected in at least
    this fraction of the compartment's cells (the null draws its random sets from them).
    calibration: None, or a dict with condition_key, donor_key and the arguments n_random, size_bin_ratio,
    loocv, seed, min_cells of calibration.random_set_stats; the result's null then holds the random-set
    statistics of each compartment, scored with the same genes, batch method and kwargs.
    log_path: file that receives scroma's own printed output (default: stderr).
    progress: optional callable(str) for one line per compartment.
    Without the new arguments (batch_method, batch_method_kwargs, protect_key, calibration) the scroma
    calls and the tables are those of plain scoring (profile v1).
    """
    scroma = import_scroma()
    import anndata as ad

    if gmt is None or not Path(gmt).exists():
        raise FileNotFoundError(f"gene-set file not found: {gmt}")
    gmt = str(Path(gmt).resolve())
    gene_sets = read_gmt(gmt)
    obs = adata.obs
    protect_key = protect_key if batch_key else None
    cal = dict(calibration) if calibration else None
    needed = [compartment_key] + ([batch_key] if batch_key else []) + ([protect_key] if protect_key else [])
    if cal:
        needed += [cal["condition_key"], cal["donor_key"]]
    for key in dict.fromkeys(needed):
        if key not in obs.columns:
            raise KeyError(f"obs has no column '{key}'; columns: {', '.join(map(str, obs.columns))}")
    genes_all = np.asarray(adata.var_names.astype(str))
    if len(set(genes_all)) != len(genes_all):
        raise ValueError("gene names are not unique; run adata.var_names_make_unique() first")
    X = adata.X if sparse.issparse(adata.X) else sparse.csr_matrix(np.asarray(adata.X))
    X = X.tocsr()
    comps = levels(obs[compartment_key]) if compartments is None else [str(c) for c in compartments]
    comp_labels = obs[compartment_key].astype(str).to_numpy()

    activity_rows, weight_frames, scores, null = [], [], {}, {}
    info = {"method": settings.method_name(batch_key), "batch_key": batch_key, "iters": int(iters),
            "min_cell_frac": float(min_cell_frac), "loocv_on": True, "n_workers": N_WORKERS,
            "scroma_version": getattr(scroma, "__version__", "unknown"), "scroma_file": scroma.__file__,
            "gmt": gmt, "n_gene_sets_in_gmt": len(gene_sets), "orientation_rule":
            "score correlates positively with the mean z-scored expression of the set's scored genes",
            "compartments": {}}
    if batch_key and (batch_method != "residualized" or batch_method_kwargs or protect_key):
        info["method"] = settings.method_name(batch_key, batch_method, protect_key)
        info.update(batch_method=batch_method, batch_method_kwargs=batch_method_kwargs,
                    protection=protection(batch_key, batch_method, protect_key, batch_method_kwargs))
    if cal:
        info["calibration"] = cal
    t_all = time.time()
    for comp in comps:
        t0 = time.time()
        mask = comp_labels == comp
        n = int(mask.sum())
        entry = {"n_cells": n}
        info["compartments"][comp] = entry
        if n < MIN_CELLS_SCORE:
            entry["skipped"] = f"fewer than {MIN_CELLS_SCORE} cells"
            continue
        Xc = X[mask]
        detected = np.asarray((Xc > 0).sum(axis=0)).ravel() / n
        keep = detected >= min_cell_frac
        Xk = Xc[:, keep].astype(np.float32).tocsr()
        genes = genes_all[keep]
        cells = np.asarray(adata.obs_names[mask].astype(str))
        obs_in = pd.DataFrame(index=pd.Index(cells))
        if batch_key:
            obs_in[batch_key] = obs[batch_key].astype(str).to_numpy()[mask]
        if protect_key and protect_key != batch_key:
            obs_in[protect_key] = obs[protect_key].astype(str).to_numpy()[mask]
        ad_in = ad.AnnData(X=Xk.copy(), obs=obs_in, var=pd.DataFrame(index=pd.Index(genes)))
        np.random.seed(0)  # the tested sets' randomized SVD draws from the global generator
        with stdout_redirected(log_path), single_threaded_blas():
            if batch_key is None:
                roma = scroma.ROMA()
                roma.adata = ad_in
                roma.gmt = gmt
                roma.compute("all", parallel=N_WORKERS > 1, iters=int(iters), loocv_on=True)
            else:
                roma = scroma.BatchAwareROMA()
                roma.adata = ad_in
                roma.gmt = gmt
                roma.compute(selected_gene_sets="all", batch_key=batch_key, batch_method=batch_method,
                             batch_method_kwargs=None if batch_method_kwargs is None else dict(batch_method_kwargs),
                             cell_type_key=protect_key, evaluate_integration=False, parallel=N_WORKERS > 1,
                             iters=int(iters), loocv_on=True)
        stats = ad_in.uns["ROMA_stats"]
        results = ad_in.uns["ROMA"]

        mu = np.asarray(Xk.mean(axis=0)).ravel()
        sd = np.sqrt(np.maximum(np.asarray(Xk.multiply(Xk).mean(axis=0)).ravel() - mu ** 2, 0))
        pos = {g: i for i, g in enumerate(genes)}
        Xk_cols = Xk.tocsc()
        comp_scores, orientation = {}, {}
        for gs in sorted(results):
            res = results[gs]
            subsetlist = np.asarray(res.subsetlist).astype(str)
            outliers = sorted(int(i) for i in (res.outliers or []))
            used = np.delete(subsetlist, outliers) if outliers else subsetlist
            pc = np.asarray(res.svd.components_[0], dtype=float).ravel()
            if pc.shape[0] != n:
                raise RuntimeError(f"{comp}/{gs}: {pc.shape[0]} scores for {n} cells")
            idx = np.array([pos[g] for g in used], dtype=int)
            sign, r = _orient(pc, Xk_cols, idx, mu, sd)
            s = sign * pc
            s = (s - s.mean()) / s.std() if s.std() > 0 else np.zeros_like(s)
            comp_scores[gs] = s.astype(np.float32)
            orientation[gs] = {"flipped": bool(sign < 0), "abs_r": None if np.isnan(r) else round(r, 4)}
            w = np.asarray(res.projections_1, dtype=float).ravel()
            if w.shape[0] == used.shape[0]:
                order = np.argsort(-sign * w, kind="stable")
                weight_frames.append(pd.DataFrame({"compartment": comp, "gene_set": gs, "gene": used[order],
                                                   "weight": (sign * w)[order]}))
            st = stats.loc[gs]
            activity_rows.append({"compartment": comp, "gene_set": gs, "n_genes": int(used.shape[0]),
                                  "L1": float(st["L1"]), "median_exp": sign * float(st["Median Exp"]),
                                  "q_L1": float(st["q L1"]), "q_median_exp": float(st["q Med Exp"])})
        scores[comp] = pd.DataFrame(comp_scores, index=pd.Index(cells, name="cell"))
        entry.update({"n_genes_kept": int(keep.sum()), "n_sets_scored": len(results),
                      "sets_not_scored": sorted(set(gene_sets) - set(results)),
                      "seconds": round(time.time() - t0, 1), "orientation": orientation})
        line = f"{comp}: {n} cells, {int(keep.sum())} genes, {len(results)} sets, {time.time() - t0:.0f} s"
        if cal and results:
            t1 = time.time()
            null[comp] = _random_set_null(Xk, results, obs, mask, batch_key, batch_method, batch_method_kwargs,
                                          protect_key, cal, comp)
            entry["seconds_calibration"] = round(time.time() - t1, 1)
            line += f", {null[comp]['meta']['n_random']} random sets per size in {time.time() - t1:.0f} s"
        if progress:
            progress(line)

    activity = pd.DataFrame(activity_rows, columns=ACTIVITY_COLUMNS[:-1])
    activity["active"] = (activity["q_L1"] <= settings.Q_THRESHOLD) | (activity["q_median_exp"] <= settings.Q_THRESHOLD)
    weights = pd.concat(weight_frames, ignore_index=True) if weight_frames else pd.DataFrame(columns=WEIGHT_COLUMNS)
    info["seconds"] = round(time.time() - t_all, 1)
    return ScoreResult(activity=activity[ACTIVITY_COLUMNS], scores=scores, weights=weights[WEIGHT_COLUMNS], info=info,
                       null=null)


def _random_set_null(Xk, results, obs, mask, batch_key, batch_method, batch_method_kwargs, protect_key, cal, comp):
    """Random-set statistics of one compartment, with the scoring's genes, batch method and kwargs."""
    from . import calibration

    kwargs = dict(batch_method_kwargs or {})
    if batch_key and protection(batch_key, batch_method, protect_key, batch_method_kwargs)["protected"]:
        kwargs["bio_labels"] = obs[protect_key].astype(str).to_numpy()[mask]  # as BatchAwareROMA.compute does
    sizes = {gs: len(results[gs].subsetlist) for gs in results}
    with single_threaded_blas():
        stats = calibration.random_set_stats(
            Xk, sizes, obs[cal["condition_key"]].astype(str).to_numpy()[mask],
            obs[cal["donor_key"]].astype(str).to_numpy()[mask],
            batch_labels=obs[batch_key].astype(str).to_numpy()[mask] if batch_key else None,
            method=batch_method, method_kwargs=kwargs, n_random=int(cal.get("n_random", 1000)),
            size_bin_ratio=float(cal.get("size_bin_ratio", 1.0)), loocv=bool(cal.get("loocv", True)),
            seed=int(cal.get("seed", 0)), seed_key=comp, min_cells=int(cal.get("min_cells", settings.MIN_CELLS_CONTRAST)),
            n_workers=N_WORKERS)
    stats["meta"].update(compartment=str(comp), condition_key=cal["condition_key"], donor_key=cal["donor_key"],
                         protect_key=protect_key, batch_key=batch_key)
    return stats


def contrast(scores: dict, obs: pd.DataFrame, condition_key: str = "condition", reference: str = "reference",
             donor_key: str = "donor", donors=None, min_cells: int = settings.MIN_CELLS_CONTRAST) -> pd.DataFrame:
    """Compare every condition with the reference, per compartment and donor.

    For each donor: (mean score in the condition - mean score in the reference) divided by
    the pooled within-donor SD of the two groups; NA when either group has fewer than
    min_cells cells. effect = mean of the donor effects that are not NA.
    n_donors_same_sign = donors whose effect has the sign of `effect`. No p-values.
    """
    for key in (condition_key, donor_key):
        if key not in obs.columns:
            raise KeyError(f"obs has no column '{key}'; columns: {', '.join(map(str, obs.columns))}")
    all_conditions = levels(obs[condition_key])
    if reference not in all_conditions:
        raise ValueError(f"reference '{reference}' is not a level of obs['{condition_key}']: {', '.join(all_conditions)}")
    conditions = [c for c in all_conditions if c != reference]
    donors = levels(obs[donor_key]) if donors is None else [str(d) for d in donors]
    frames = []
    for comp, S in scores.items():
        missing = S.index.difference(obs.index)
        if len(missing):
            raise KeyError(f"{len(missing)} scored cells of {comp} are not in the data, e.g. {missing[0]}")
        o = obs.loc[S.index]
        cond = o[condition_key].astype(str).to_numpy()
        don = o[donor_key].astype(str).to_numpy()
        V = S.to_numpy(dtype=float)
        sets = list(S.columns)
        is_ref = cond == reference
        n_ref = int(is_ref.sum())
        for c in conditions:
            is_c = cond == c
            E = np.full((len(donors), len(sets)), np.nan)
            for j, d in enumerate(donors):
                a, b = is_c & (don == d), is_ref & (don == d)
                na, nb = int(a.sum()), int(b.sum())
                if na < min_cells or nb < min_cells:
                    continue
                A, B = V[a], V[b]
                pooled = np.sqrt(((na - 1) * A.var(axis=0, ddof=1) + (nb - 1) * B.var(axis=0, ddof=1)) / (na + nb - 2))
                with np.errstate(divide="ignore", invalid="ignore"):
                    E[j] = np.where(pooled > 0, (A.mean(axis=0) - B.mean(axis=0)) / pooled, np.nan)
            n_ok = np.isfinite(E).sum(axis=0)
            with np.errstate(invalid="ignore"):
                effect = np.where(n_ok > 0, np.nansum(E, axis=0) / np.maximum(n_ok, 1), np.nan)
            same = ((np.sign(E) == np.sign(effect)) & np.isfinite(E) & (effect != 0)).sum(axis=0)
            frame = {"condition": c, "compartment": comp, "gene_set": sets, "n_cond": int(is_c.sum()),
                     "n_ref": n_ref, "effect": effect}
            frame.update({f"effect_{d}": E[j] for j, d in enumerate(donors)})
            frame["n_donors_same_sign"] = same.astype(int)
            frames.append(pd.DataFrame(frame))
    cols = contrast_columns(donors)
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)[cols]


def add_calibrated_contrast(con: pd.DataFrame, nulls: dict, reference: str = "reference",
                            min_cells: int = settings.MIN_CELLS_CONTRAST) -> pd.DataFrame:
    """The contrasts table with p_contrast and q_contrast after n_donors_same_sign.

    p_contrast: two-sided empirical p of the row's effect among the effects of random gene sets of the same
    size bin, computed in the same way on the same cells (calibration.empirical_p). q_contrast:
    Benjamini-Hochberg over the gene sets of that condition and compartment. nulls: compartment ->
    random-set statistics (ScoreResult.null, or read_null()). NA where a compartment has no null.
    """
    from . import calibration

    con = con.copy()
    p, q = calibration.calibrated_p(con, nulls, reference, min_cells)
    at = list(con.columns).index("n_donors_same_sign") + 1
    con.insert(at, "p_contrast", p)
    con.insert(at + 1, "q_contrast", q)
    return con


def gene_agreement(adata, con: pd.DataFrame, scores: dict, weights: pd.DataFrame, condition_key: str = "condition",
                   reference: str = "reference", donor_key: str = "donor",
                   min_cells: int = settings.MIN_CELLS_CONTRAST) -> pd.Series:
    """genes_agree for every row of a contrasts table.

    The share of the set's scored genes (gene_weights) whose mean log-normalised expression,
    condition minus reference within each donor and averaged over the donors with at least
    min_cells cells in both groups, has the sign of the row's effect. It checks that the
    set's genes move with the score. NA when no donor has enough cells or the effect is NA.
    """
    out = pd.Series(np.nan, index=con.index, dtype=float)
    pos = {g: i for i, g in enumerate(map(str, adata.var_names))}
    for comp, block in con.groupby("compartment", sort=False):
        if comp not in scores:
            continue
        w = weights[weights["compartment"].astype(str) == str(comp)]
        union = [g for g in dict.fromkeys(w["gene"].astype(str)) if g in pos]
        if not union:
            continue
        col_of = {g: j for j, g in enumerate(union)}
        set_cols = {s: np.array([col_of[g] for g in grp.astype(str) if g in col_of])
                    for s, grp in w.groupby("gene_set")["gene"]}
        sub = adata[scores[comp].index]
        X = sub.X if sparse.issparse(sub.X) else sparse.csr_matrix(np.asarray(sub.X))
        Xg = X.tocsc()[:, [pos[g] for g in union]].tocsr()
        cond = sub.obs[condition_key].astype(str).to_numpy()
        don = sub.obs[donor_key].astype(str).to_numpy()
        ref_mean = {}
        for d in sorted(set(don)):
            b = (cond == reference) & (don == d)
            if b.sum() >= min_cells:
                ref_mean[d] = np.asarray(Xg[b].mean(axis=0)).ravel()
        for c, rows in block.groupby("condition", sort=False):
            diffs = []
            for d, mref in ref_mean.items():
                a = (cond == str(c)) & (don == d)
                if a.sum() >= min_cells:
                    diffs.append(np.asarray(Xg[a].mean(axis=0)).ravel() - mref)
            if not diffs:
                continue
            sign = np.sign(np.mean(diffs, axis=0))
            for idx, gs, eff in zip(rows.index, rows["gene_set"], rows["effect"]):
                cols = set_cols.get(gs)
                if cols is not None and cols.size and np.isfinite(eff) and eff != 0:
                    out[idx] = float(np.mean(sign[cols] == np.sign(eff)))
    return out


def add_gene_agreement(con: pd.DataFrame, adata, scores: dict, weights: pd.DataFrame, condition_key: str = "condition",
                       reference: str = "reference", donor_key: str = "donor") -> pd.DataFrame:
    """The contrasts table with genes_agree as its last column."""
    con = con.copy()
    con["genes_agree"] = gene_agreement(adata, con, scores, weights, condition_key, reference, donor_key)
    return con


# ---------------------------------------------------------------------------- files

def write_tsv(df: pd.DataFrame, path) -> Path:
    path = Path(path)
    df.to_csv(path, sep="\t", index=False, float_format="%.4g", na_rep="NA")
    return path


def write_scores(scores: dict, out_dir) -> list[Path]:
    out_dir = Path(out_dir)
    paths = []
    for comp, S in scores.items():
        path = out_dir / f"cell_scores_{safe_name(comp)}.parquet"
        S.to_parquet(path)
        paths.append(path)
    return paths


def read_scores(folder, compartments=None) -> dict[str, pd.DataFrame]:
    """cell_scores_<compartment>.parquet files of a folder, keyed by compartment.

    compartments: labels to map file names back to (file names use safe_name()).
    """
    folder = Path(folder)
    order = [safe_name(c) for c in (compartments or [])]
    by_file = {safe_name(c): c for c in (compartments or [])}
    paths = sorted(folder.glob("cell_scores_*.parquet"),
                   key=lambda p: (order.index(p.stem[12:]) if p.stem[12:] in order else len(order), p.stem))
    scores = {}
    for path in paths:  # in the order of `compartments`, then by file name
        key = path.stem[len("cell_scores_"):]
        S = pd.read_parquet(path)
        S.index = S.index.astype(str)
        scores[by_file.get(key, key)] = S
    if not scores:
        raise FileNotFoundError(f"no cell_scores_*.parquet in {folder}; score the pathways first")
    return scores


def null_path(out_dir, comp) -> Path:
    return Path(out_dir) / f"random_sets_{safe_name(comp)}.npz"


def write_null(null: dict, out_dir, extra_meta: dict | None = None) -> list[Path]:
    """random_sets_<compartment>.npz: the random-set statistics the contrast step calibrates with."""
    from . import calibration

    paths = []
    for comp, stats in null.items():
        path = null_path(out_dir, comp)
        calibration.write_null(stats, path, dict(extra_meta or {}, compartment=str(comp)))
        paths.append(path)
    return paths


def read_null(out_dir, compartments) -> dict:
    """The random-set statistics of the compartments that have them (empty when none were computed)."""
    from . import calibration

    return {str(c): calibration.read_null(null_path(out_dir, c)) for c in compartments
            if null_path(out_dir, c).exists()}


def write_score_tables(result: ScoreResult, out_dir) -> list[Path]:
    """activity.tsv, cell_scores_<compartment>.parquet and gene_weights.tsv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [write_tsv(result.activity, out_dir / "activity.tsv")]
    paths += write_scores(result.scores, out_dir)
    paths.append(write_tsv(result.weights, out_dir / "gene_weights.tsv"))
    return paths
