---
description: Calibrated pathway activity for single-cell RNA-seq data (scROMA). Scores every gene set, such as the MSigDB Hallmark sets, in each single cell within each compartment or cell type, so it sees a programme that changes in only part of a condition's cells. Compares each condition with the reference within each donor, and calibrates every comparison against random gene sets of the same size scored on the same cells, so that a set counts only when it moves more than random genes do; this absorbs changes that move all genes, such as differences in sequencing depth. Use it to find which programmes a condition changes, in which compartment and in which direction, from an AnnData file (.h5ad) with condition, donor and compartment labels and a GMT file of gene sets.
---

## When to use

Use scROMA to find which gene-set programmes a condition changes compared with a reference, in which compartment, and in which direction. It needs an AnnData file with log-normalised expression in X (log1p of counts per 10,000), gene symbols as variable names, three cell labels in obs (condition, donor and compartment), and a GMT file of gene sets.

## Method

scROMA works on one compartment at a time and on single cells.

- Score: for each gene set, the first principal component of the set's genes in the compartment's cells. A cell's score is its position on this component, oriented so that a higher score means higher expression of the set's genes, and standardised to mean 0 and SD 1 in the compartment. Outlier genes are removed by leave-one-out.
- Activity: L1 (the share of the set's variance on the component) and median_exp (the median weight of its genes) are compared with {{iters}} random gene sets of the same size. A set is active when its q-value is at most {{q}}: its genes vary together in that compartment more than random genes do, whatever the cause.
- Contrast: within each donor, the mean score of a condition's cells minus that of the reference cells, divided by their pooled SD. The effect is the mean over donors.
- Calibration: {{n_random}} random gene sets of each size are scored and contrasted in exactly the same way, on the same cells. p_contrast is the share of random effects at least as far from the random effects' median as the set's effect, and q_contrast its Benjamini-Hochberg value over the sets of that condition and compartment. A change that moves all genes, such as lower sequencing depth, moves the random sets too, so it does not make a set significant.

The {{steps_noun}} use fixed settings: {{method}}, and genes detected in at least {{min_cell_pct}}% of a compartment's cells. Gene sets with fewer than {{min_genes}} genes in the data are not scored. The same data give the same results in every run.

## Workflow

1. Run {{describe}}. Note the conditions, the reference label, the donors, the compartments, and the cells per condition in each compartment and donor.
2. Run {{score}} once. It scores the gene sets and the random sets, which takes about {{minutes}} minutes for 7,000 cells. If it reports compartments not yet scored, run it again with the same arguments; it continues where it stopped.
3. Run {{contrast}}. It writes contrasts.tsv and prints, for every condition and compartment, the top gene sets and whether they meet the rule in "How to decide".
4. Use {{table}} to see more rows: filter by condition, compartment or gene set, sort, and show the top rows.
5. Check each candidate finding as described below, then write your conclusions.

## Outputs

activity.tsv has one row per compartment and gene set: n_genes (genes used for the score), L1, median_exp, q_L1, q_median_exp, and active (q_L1 or q_median_exp at most {{q}}).

cell_scores_<compartment>.parquet has one row per cell of the compartment (index: cell id) and one column per gene set, with the scores.

gene_weights.tsv has the columns compartment, gene_set, gene and weight. A gene's weight is its loading on the oriented component; genes with large positive weights drive the score.

contrasts.tsv has one row per condition, compartment and gene set:

- n_cond, n_ref: cells of the condition and of the reference in the compartment.
- effect_<donor>: the standardised mean difference within that donor; NA when either group has fewer than {{min_cells}} cells there.
- effect: the mean of the donor effects. Positive means that the set's genes are higher in the condition than in the reference (up); negative means lower (down).
- n_donors_same_sign: donors whose effect has the sign of effect.
- genes_agree: the share of the set's genes whose mean expression, condition minus reference within each donor, moves in the direction of the effect.
- p_contrast, q_contrast: the calibrated p-value and q-value of the effect against random gene sets.

## How to decide

Work through one condition and one compartment at a time.

1. Claim a gene set, in the direction of its effect, when all of the following hold:
   - q_contrast is at most {{max_q}};
   - {{top_rule}};
   - at least {{min_donors}} donors have data, and {{donor_rule}};
   - genes_agree is at least {{min_agree}}.
2. Check the genes. Look at the set's top genes in gene_weights.tsv: a change carried by one to three genes is not a programme.

The contrast step prints these numbers for the top sets of every condition and compartment. A condition can change a programme in several compartments: report each compartment where the rule holds. A condition without any set that meets the rule has no detectable effect.

## Pitfalls

- Active alone is not evidence of a condition effect: cell cycle, differentiation and donor differences also make sets active.
- A large effect without a small q_contrast is not evidence: random gene sets moved as much.
- A score can follow another source of variation, such as cell cycle. Its effect then has the opposite sign to the change in the set's genes, and genes_agree is low.
- An effect in one donor only is not consistent evidence, whatever its size.
- Scores have a different scale in each compartment: compare conditions within a compartment, not across compartments.
- The score step takes minutes. Run it once and reuse its tables; the contrast and table steps take seconds.

## Steps

### describe

Summarise the data: cells and genes, whether X holds log-normalised values, the labels in obs with their cell counts, cells per condition and compartment and per condition and donor, and how many gene sets have at least {{min_genes}} genes in the data.

### score

Score every gene set and the random gene sets in every compartment with the fixed settings, from the largest compartment to the smallest. If it reports compartments not yet scored, run it again. When all are done, it prints the time and writes activity.tsv, cell_scores_<compartment>.parquet, gene_weights.tsv, the random-set files and run_info.json to {{out}}.

### contrast

Compare every condition with the reference within each compartment and donor, and calibrate each effect against the random gene sets. It writes contrasts.tsv to {{out}} and prints, for every condition and compartment, the gene sets with the largest |effect|, their donor effects, genes_agree and q_contrast, and whether they meet the rule in "How to decide".

### table

Show rows of activity, contrasts or gene_weights. Filter by condition, compartment or gene set (one label or a comma-separated list), keep active sets only, sort by a column (default: |effect|, |weight| or q_L1) and show the top rows (default 20).

### guide

Return this guide: the method, the workflow, the columns of each table and how to decide.
