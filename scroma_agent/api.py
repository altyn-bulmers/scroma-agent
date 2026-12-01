"""The steps an agent runs, shared by the skill's scripts (through cli.py) and the MCP server.

Each step reads its inputs, writes full tables to the output folder and returns a short
text summary, so an agent gets the same numbers and the same text in both delivery modes.
Heavy imports happen inside the steps, so that the MCP server starts fast.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import settings

TABLES = {"activity": "activity.tsv", "contrasts": "contrasts.tsv", "gene_weights": "gene_weights.tsv"}
DEFAULT_SORT = {"activity": ("q_L1", True), "contrasts": ("effect", "abs"), "gene_weights": ("weight", "abs")}


def _read_h5ad(path):
    import anndata as ad

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"data file not found: {path}")
    return ad.read_h5ad(path)


def _fmt(df, max_rows=None) -> str:
    import pandas as pd

    if max_rows is not None:
        df = df.head(max_rows)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        return df.to_string(index=False, float_format=lambda v: f"{v:.3g}", na_rep="NA")


def _counts_line(series, max_levels=15) -> str:
    counts = series.astype(str).value_counts(sort=False)
    from .core import levels

    order = levels(series)
    items = [f"{lv} {int(counts.get(lv, 0))}" for lv in order[:max_levels]]
    more = f", ... ({len(order) - max_levels} more)" if len(order) > max_levels else ""
    return ", ".join(items) + more


def describe(data_path, gmt_path=None, condition_key="condition", compartment_key="compartment",
             donor_key="donor") -> str:
    """Cells, genes, obs labels with counts, cells per condition x compartment and condition x donor."""
    import numpy as np
    import pandas as pd

    from . import core

    adata = _read_h5ad(data_path)
    X = adata.X
    xmax = float(X.max()) if X.shape[0] else float("nan")
    kind = "raw counts (normalise and log-transform before scoring)" if core.looks_like_counts(X) \
        else f"log-normalised values (max {xmax:.3g})"
    lines = [f"{Path(data_path).name}: {adata.n_obs} cells x {adata.n_vars} genes. X: {kind}."
             + (f" Layers: {', '.join(adata.layers.keys())}." if len(adata.layers) else "")]
    lines.append("obs columns:")
    many = []
    for col in adata.obs.columns:
        s = adata.obs[col]
        n_unique = s.astype(str).nunique()
        if isinstance(s.dtype, pd.CategoricalDtype) or (s.dtype == object and n_unique <= 50):
            lines.append(f"- {col} ({n_unique} values): {_counts_line(s)}")
        else:
            many.append(col)
    if many:
        lines.append(f"- numeric or many-valued: {', '.join(map(str, many))}")
    obs = adata.obs
    for a, b in [(condition_key, compartment_key), (condition_key, donor_key)]:
        if a in obs.columns and b in obs.columns:
            tab = pd.crosstab(obs[a].astype(str), obs[b].astype(str))
            tab = tab.loc[core.levels(obs[a]), core.levels(obs[b])]
            lines.append(f"Cells per {a} and {b}:")
            lines.append(tab.to_string())
    if gmt_path:
        sets = core.read_gmt(gmt_path)
        genes = set(map(str, adata.var_names))
        found = np.array([sum(g in genes for g in v) for v in sets.values()])
        lines.append(f"{Path(gmt_path).name}: {len(sets)} gene sets; {int((found >= settings.MIN_GENES).sum())} have at "
                     f"least {settings.MIN_GENES} genes in the data (median {int(np.median(found))} genes found per set).")
    return "\n".join(lines)


def _sha256(path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(data_path, gmt_path, out_dir, compartment_key="compartment", progress=None,
          budget_minutes=settings.SCORE_BUDGET_MINUTES, profile=None, condition_key="condition",
          donor_key="donor") -> str:
    """Run scROMA per compartment with the recommended settings and write the score tables.

    Compartments are scored from the largest to the smallest and each one is kept in OUT/.partial as
    soon as it is done. No new compartment starts after budget_minutes, so that one call stays well
    within a command time limit; calling the step again continues with the remaining compartments.
    The final tables are written when every compartment is done. Each compartment is scored on its
    own, so the numbers do not depend on how the work was split between calls.
    profile: settings.PROFILES key (default settings.DEFAULT_PROFILE). With v2, the condition column is
    protected from the batch correction, and random gene sets are scored for the calibrated contrast; their
    statistics go to random_sets_<compartment>.npz, which the contrast step reads.
    """
    import shutil

    import pandas as pd

    from . import calibration, core

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    adata = _read_h5ad(data_path)
    if core.looks_like_counts(adata.X):
        raise ValueError("X looks like raw counts; scROMA needs log-normalised values (log1p of counts per 10k) in X")
    if compartment_key not in adata.obs.columns:
        raise KeyError(f"obs has no column '{compartment_key}'; columns: {', '.join(map(str, adata.obs.columns))}")
    if not Path(gmt_path).exists():
        raise FileNotFoundError(f"gene-set file not found: {gmt_path}")
    kw = settings.score_kwargs(profile)
    if kw.get("protect_key") == "condition":  # the profile means the condition column, whatever its name
        kw["protect_key"] = condition_key
    if kw.get("calibration"):
        kw["calibration"] = dict(kw["calibration"], condition_key=condition_key, donor_key=donor_key)
    for key in [k for k in (kw.get("batch_key"), kw.get("protect_key")) if k] + (
            [condition_key, donor_key] if kw.get("calibration") else []):
        if key not in adata.obs.columns:
            raise KeyError(f"obs has no column '{key}'; columns: {', '.join(map(str, adata.obs.columns))}")
    part = out / ".partial"
    stamp = {"data": str(Path(data_path).resolve()), "data_bytes": Path(data_path).stat().st_size,
             "gmt_sha256": _sha256(gmt_path), "compartment_key": compartment_key, "settings": kw}
    if part.exists() and (not (part / "stamp.json").exists()
                          or json.loads((part / "stamp.json").read_text()) != stamp):
        shutil.rmtree(part)
    part.mkdir(exist_ok=True)
    (part / "stamp.json").write_text(json.dumps(stamp, indent=1))

    comps = core.levels(adata.obs[compartment_key])
    sizes = adata.obs[compartment_key].astype(str).value_counts()

    def is_done(c):
        return (part / f"{core.safe_name(c)}.json").exists()

    t0 = time.time()
    scored_now = []
    for comp in sorted([c for c in comps if not is_done(c)], key=lambda c: -int(sizes.get(c, 0))):
        if scored_now and (time.time() - t0) / 60 > budget_minutes:
            break
        res = core.score_compartments(adata, compartment_key, gmt_path, compartments=[comp],
                                      log_path=out / "scroma_log.txt", progress=progress, **kw)
        name = core.safe_name(comp)
        for S in res.scores.values():
            S.to_parquet(part / f"{name}.scores.parquet")
        res.activity.to_parquet(part / f"{name}.activity.parquet")
        res.weights.to_parquet(part / f"{name}.weights.parquet")
        for stats in res.null.values():
            calibration.write_null(stats, part / f"{name}.null.npz")
        (part / f"{name}.json").write_text(json.dumps(res.info, indent=1, default=str))  # written last: done
        scored_now.append(comp)

    remaining = [c for c in comps if not is_done(c)]
    minutes_now = (time.time() - t0) / 60
    if remaining:
        return (f"Scored {', '.join(scored_now)} in {minutes_now:.1f} min. Not yet scored: {', '.join(remaining)}. "
                "Run the same command again to score them; finished compartments are kept. The tables are written "
                "when every compartment is done.")

    infos = {c: json.loads((part / f"{core.safe_name(c)}.json").read_text()) for c in comps}
    act_parts = [pd.read_parquet(part / f"{core.safe_name(c)}.activity.parquet") for c in comps]
    w_parts = [pd.read_parquet(part / f"{core.safe_name(c)}.weights.parquet") for c in comps]
    act = pd.concat(act_parts, ignore_index=True)[core.ACTIVITY_COLUMNS]
    weights = pd.concat(w_parts, ignore_index=True)[core.WEIGHT_COLUMNS]
    scores = {c: pd.read_parquet(part / f"{core.safe_name(c)}.scores.parquet")
              for c in comps if (part / f"{core.safe_name(c)}.scores.parquet").exists()}
    for old in list(out.glob("cell_scores_*.parquet")) + list(out.glob("random_sets_*.npz")):
        old.unlink()
    for c in comps:
        if (part / f"{core.safe_name(c)}.null.npz").exists():
            shutil.copyfile(part / f"{core.safe_name(c)}.null.npz", core.null_path(out, c))
    core.write_tsv(act, out / "activity.tsv")
    core.write_scores(scores, out)
    core.write_tsv(weights, out / "gene_weights.tsv")
    first = next(iter(infos.values()))
    info = {k: v for k, v in first.items() if k not in ("compartments", "seconds")}
    info.update(data=str(data_path), compartments={c: i["compartments"][c] for c, i in infos.items()})
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str))

    total = sum(e.get("seconds", 0) + e.get("seconds_calibration", 0) for e in info["compartments"].values()) / 60
    method = settings.method_name(kw["batch_key"], kw.get("batch_method", "residualized"), kw.get("protect_key"))
    lines = [f"Scored the gene sets of {Path(gmt_path).name} in {len(scores)} compartments in {total:.1f} min of "
             f"computing ({method}, {kw['iters']} random gene sets per set size, genes "
             f"detected in at least {kw['min_cell_frac']:.0%} of a compartment's cells, {core.N_WORKERS} workers)."]
    if kw.get("calibration"):
        cal = kw["calibration"]
        lines.append(f"For the calibrated contrast, {cal['n_random']} random gene sets per set size were scored in the "
                     "same way in each compartment (random_sets_<compartment>.npz).")
    rows = []
    for comp, e in info["compartments"].items():
        a = act[act.compartment == comp]
        rows.append({"compartment": comp, "cells": e["n_cells"], "genes_used": e.get("n_genes_kept", 0),
                     "sets_scored": e.get("n_sets_scored", 0), "active": int(a["active"].sum()),
                     "minutes": round(e.get("seconds", 0) / 60, 1)})
    lines.append(_fmt(pd.DataFrame(rows)))
    skipped = {c: e["skipped"] for c, e in info["compartments"].items() if "skipped" in e}
    if skipped:
        lines.append("Not scored: " + "; ".join(f"{c} ({why})" for c, why in skipped.items()))
    lines.append("Active sets with the smallest q-values per compartment (q_L1, q_median_exp):")
    for comp in scores:
        a = act[(act.compartment == comp) & act.active].copy()
        a["qmin"] = a[["q_L1", "q_median_exp"]].min(axis=1)
        a = a.sort_values(["qmin", "gene_set"]).head(6)
        items = [f"{r.gene_set} ({r.q_L1:.2g}, {r.q_median_exp:.2g})" for r in a.itertuples()]
        lines.append(f"- {comp}: " + ("; ".join(items) if items else "none"))
    lines.append(f"Wrote activity.tsv, gene_weights.tsv, cell_scores_<compartment>.parquet and run_info.json to {out}.")
    return "\n".join(lines)


def annotate(con, activity=None, rule="v1", **thresholds):
    """Apply a decision rule to a contrasts table that has the genes_agree column.

    Adds ratio (|effect| over the median |effect| of all gene sets of that condition and compartment),
    rank, active and meets_rule.
    rule "v1" (the default of this function): the set with the largest |effect| there, |effect| >=
    MIN_EFFECT (MIN_EFFECT_SMALL when the condition has fewer than SMALL_GROUP cells), at least two donors
    with data that all agree in sign with |effect| >= MIN_DONOR_EFFECT each, the set active or ratio >=
    STANDOUT_RATIO, and genes_agree >= MIN_GENES_AGREE.
    rule "v2" (needs q_contrast): q_contrast <= max_q, |effect| >= min_effect, at least min_donors donors with
    data that all agree in sign with |effect| >= min_donor_effect each, genes_agree >= min_genes_agree, with
    top_k (an integer) a rank by |effect| within the top top_k of its condition and compartment, and with
    top_only the largest |effect| there (the same as top_k=1). Thresholds default to settings.RULE_V2; keyword
    arguments override them.
    """
    import numpy as np

    if "genes_agree" not in con.columns:
        raise ValueError("the contrasts table has no genes_agree column; run the contrast step")
    if rule not in ("v1", "v2"):
        raise ValueError(f"unknown rule '{rule}'; choose v1 or v2")
    if rule == "v1" and thresholds:
        raise ValueError("the v1 rule takes no thresholds; it is fixed by settings.py")
    if rule == "v2" and "q_contrast" not in con.columns:
        raise ValueError("the v2 rule needs the q_contrast column; score with the v2 profile and run the contrast step")
    df = con.copy()
    donors = [c[len("effect_"):] for c in con.columns if c.startswith("effect_")]
    size = df["effect"].abs()
    groups = [df["condition"], df["compartment"]]
    df["ratio"] = size / size.groupby(groups).transform("median").replace(0, np.nan)
    df["rank"] = size.groupby(groups).rank(ascending=False, method="first")
    if activity is not None:
        df = df.merge(activity[["compartment", "gene_set", "active"]], on=["compartment", "gene_set"], how="left")
        df["active"] = df["active"].fillna(False).astype(bool)
    else:
        df["active"] = False
    E = df[[f"effect_{d}" for d in donors]]
    n_data = E.notna().sum(axis=1)
    if rule == "v2":
        t = dict(settings.RULE_V2)
        unknown = set(thresholds) - set(t)
        if unknown:
            raise ValueError(f"unknown thresholds for rule v2: {', '.join(sorted(unknown))}")
        t.update(thresholds)
        donors_ok = (df["n_donors_same_sign"] == n_data) & (n_data >= int(t["min_donors"]))
        donors_ok &= (E.abs().fillna(np.inf) >= float(t["min_donor_effect"])).all(axis=1)
        ok = ((df["q_contrast"] <= float(t["max_q"])) & (size >= float(t["min_effect"])) & donors_ok
              & (df["genes_agree"] >= float(t["min_genes_agree"])))
        if t["top_only"]:
            ok &= df["rank"] == 1
        if t.get("top_k") is not None:
            ok &= df["rank"] <= int(t["top_k"])
        df["meets_rule"] = ok.fillna(False).astype(bool)
        return df
    floor = np.where(df["n_cond"] < settings.SMALL_GROUP, settings.MIN_EFFECT_SMALL, settings.MIN_EFFECT)
    donors_ok = (df["n_donors_same_sign"] == n_data) & (n_data >= 2)
    donors_ok &= (E.abs().fillna(np.inf) >= settings.MIN_DONOR_EFFECT).all(axis=1)
    df["meets_rule"] = ((df["rank"] == 1) & (size >= floor) & donors_ok
                        & (df["active"] | (df["ratio"] >= settings.STANDOUT_RATIO))
                        & (df["genes_agree"] >= settings.MIN_GENES_AGREE))
    return df


def gene_agreement(adata, con, scores, weights, condition_key="condition", reference="reference", donor_key="donor"):
    """genes_agree for every row of a contrasts table (see core.gene_agreement)."""
    from . import core

    return core.gene_agreement(adata, con, scores, weights, condition_key, reference, donor_key)


def contrast(data_path, out_dir, condition_key="condition", reference="reference", donor_key="donor") -> str:
    """Per-donor standardised mean differences of the scores, condition minus reference, with genes_agree.

    When the score step wrote random_sets_<compartment>.npz (profile v2), the table also gets p_contrast and
    q_contrast (core.add_calibrated_contrast) and the summary applies the v2 rule.
    """
    import pandas as pd

    from . import core

    out = Path(out_dir)
    adata = _read_h5ad(data_path)
    for key in (condition_key, donor_key):
        if key not in adata.obs.columns:
            raise KeyError(f"obs has no column '{key}'; columns: {', '.join(map(str, adata.obs.columns))}")
    for name in ("activity.tsv", "gene_weights.tsv"):
        if not (out / name).exists():
            raise FileNotFoundError(f"{out / name} does not exist; run the score step first")
    activity = pd.read_csv(out / "activity.tsv", sep="\t")
    weights = pd.read_csv(out / "gene_weights.tsv", sep="\t")
    scores = core.read_scores(out, list(activity["compartment"].astype(str).unique()))
    con = core.contrast(scores, adata.obs, condition_key, reference, donor_key)
    con = core.add_gene_agreement(con, adata, scores, weights, condition_key, reference, donor_key)
    nulls = core.read_null(out, list(scores))
    if nulls:
        keys = {(s["meta"].get("condition_key"), s["meta"].get("donor_key")) for s in nulls.values()}
        if keys != {(condition_key, donor_key)}:
            raise ValueError(f"the random gene sets were scored with condition and donor columns {sorted(keys)}, not "
                             f"('{condition_key}', '{donor_key}'); run the score step again with the same columns")
        con = core.add_calibrated_contrast(con, nulls, reference)
    core.write_tsv(con, out / "contrasts.tsv")
    if nulls:
        return _calibrated_summary(con, activity, reference, len(scores), out)
    donors = [c[len("effect_"):] for c in con.columns if c.startswith("effect_")]
    conds = list(dict.fromkeys(con["condition"]))
    lines = [f"Compared {len(conds)} conditions with '{reference}' in {len(scores)} compartments "
             f"({con['gene_set'].nunique()} gene sets): {len(con)} rows in {out / 'contrasts.tsv'}."]
    df = annotate(con, activity)
    top = df[df["rank"] == 1].copy()
    top["rule"] = top["meets_rule"].map({True: "yes", False: "no"})
    lines.append("The gene set with the largest |effect| in each condition and compartment. ratio: |effect| over the "
                 "median |effect| of all sets there. genes_agree: share of the set's genes that shift in the direction "
                 "of the effect. rule: whether it meets the rule in the guide. NA: fewer than "
                 f"{settings.MIN_CELLS_CONTRAST} cells in a group of that donor.")
    cols = (["condition", "compartment", "gene_set", "effect", "ratio"] + [f"effect_{d}" for d in donors]
            + ["active", "genes_agree", "n_cond", "rule"])
    lines.append(_fmt(top[cols]))
    none = [c for c in conds if c not in set(top.loc[top["meets_rule"], "condition"])]
    if none:
        lines.append("Conditions without a set that meets the rule: " + ", ".join(none))
    return "\n".join(lines)


def _calibrated_summary(con, activity, reference, n_comps, out, max_rows=40) -> str:
    """Summary of a calibrated contrasts table: the sets that meet the v2 rule."""
    donors = [c[len("effect_"):] for c in con.columns if c.startswith("effect_")]
    conds = list(dict.fromkeys(con["condition"]))
    t = settings.RULE_V2
    lines = [f"Compared {len(conds)} conditions with '{reference}' in {n_comps} compartments "
             f"({con['gene_set'].nunique()} gene sets): {len(con)} rows in {out / 'contrasts.tsv'}.",
             "p_contrast compares each set's effect with the effects of random gene sets of the same size scored on the "
             "same cells; q_contrast corrects it over the gene sets of that condition and compartment (Benjamini-"
             f"Hochberg). Sets that meet the rule: q_contrast <= {t['max_q']:g}, all donors with data agree in sign "
             f"(at least {t['min_donors']}), genes_agree >= {t['min_genes_agree']:g}"
             + (f", |effect| >= {t['min_effect']:g}" if t["min_effect"] > 0 else "")
             + (f", |effect| within the top {t['top_k']} of its condition and compartment"
                if t.get("top_k") is not None else "") + "."]
    df = annotate(con, activity, rule="v2")
    hits = df[df["meets_rule"]].copy()
    hits["abs"] = hits["effect"].abs()
    hits = hits.sort_values(["condition", "compartment", "q_contrast", "abs"], ascending=[True, True, True, False])
    cols = (["condition", "compartment", "gene_set", "effect"] + [f"effect_{d}" for d in donors]
            + ["p_contrast", "q_contrast", "genes_agree", "n_cond"])
    if len(hits):
        more = f" (the first {max_rows} of {len(hits)})" if len(hits) > max_rows else ""
        lines.append(f"Sets that meet the rule{more}:")
        lines.append(_fmt(hits[cols], max_rows))
    else:
        lines.append("No set meets the rule.")
    none = [c for c in conds if c not in set(hits["condition"])]
    if none:
        lines.append("Conditions without a set that meets the rule: " + ", ".join(none))
    return "\n".join(lines)


def table(out_dir, name="contrasts", condition=None, compartment=None, gene_set=None, active_only=False,
          sort_by=None, top_n=20) -> str:
    """Filter, sort and show the top rows of activity, contrasts or gene_weights."""
    import pandas as pd

    out = Path(out_dir)
    name = name.replace(".tsv", "")
    if name not in TABLES:
        raise ValueError(f"unknown table '{name}'; choose one of {', '.join(TABLES)}")
    path = out / TABLES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist yet; run the step that writes it first")
    df = pd.read_csv(path, sep="\t")
    for col, val in (("condition", condition), ("compartment", compartment), ("gene_set", gene_set)):
        if val:
            if col not in df.columns:
                raise ValueError(f"{name} has no column '{col}'")
            wanted = [v.strip() for v in str(val).split(",")]
            df = df[df[col].astype(str).isin(wanted)]
    if active_only:
        if name == "activity":
            df = df[df["active"]]
        else:
            act = pd.read_csv(out / TABLES["activity"], sep="\t")
            df = df.merge(act[["compartment", "gene_set", "active"]], on=["compartment", "gene_set"])
            df = df[df["active"]].drop(columns="active")
    col, how = DEFAULT_SORT[name]
    if sort_by:
        if sort_by not in df.columns:
            raise ValueError(f"cannot sort by '{sort_by}'; columns: {', '.join(df.columns)}")
        if sort_by in ("effect", "weight") or sort_by.startswith("effect_"):
            how = "abs"
        else:
            how = sort_by.startswith(("q_", "p_")) or sort_by in ("gene_set", "gene", "condition", "compartment")
        col = sort_by
    if how == "abs":
        df = df.reindex(df[col].abs().sort_values(ascending=False).index)
    else:
        df = df.sort_values(col, ascending=bool(how))
    n = len(df)
    top_n = max(1, int(top_n or 20))
    head = f"{name}: {n} rows match" + (f"; showing the first {min(n, top_n)} sorted by {col}" if n else "") + "."
    return head + ("\n" + _fmt(df, top_n) if n else "")
