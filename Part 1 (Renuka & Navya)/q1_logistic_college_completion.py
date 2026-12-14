"""Question 1: which characteristics separate people who complete college by 25?

Interpretable half of Question 1: logistic regression with a lasso penalty,
evaluated with 5-fold cross-validation, plus an odds-ratio model for
interpretation. The fold assignment is saved so the flexible-model half
(random forest / boosting) can be scored on exactly the same folds.

Input: cleaned/nlsy97_cleaned.csv (made by clean_nlsy97.py).
Run from the project root:
    .venv/bin/python "Part 1 (Renuka & Navya)/q1_logistic_college_completion.py"

Shared output (next to this script, used by both Q1 models):
    cv_folds.csv                  id -> fold (1-5); the other Q1 model must use these folds

Outputs (in lasso_logistic_output/ next to this script):
    cv_predictions.csv            out-of-fold predicted probabilities
    model_performance.csv         cross-validated AUC, log loss, Brier, accuracy
    predictor_blocks.csv          CV AUC as groups of predictors are added
    odds_ratios.csv               odds ratios (imputed and complete-case) + lasso coefficients
    fig1_completion_rates.png     completion rate by key characteristics
    fig2_odds_ratios.png          adjusted odds ratios with 95% CIs
    fig3_model_performance.png    ROC by predictor block, calibration
    q1_summary.txt                written summary of the results
"""

import argparse
import inspect
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (accuracy_score, brier_score_loss, log_loss,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUTCOME = "compcoll_age25"
SEED = 486
N_FOLDS = 5

# Predictors, all measured at age 17 or earlier. Employment columns, id, dob
# and total_weeks are excluded (see cleaned/cleaning_notes.md).
CONTINUOUS = ["age97", "father_educ_years", "mother_educ_years", "log_parinc",
              "sibsz", "asvab_mv_pct", "grades8th", "gpa", "peers_college_ord",
              "delinq", "res_children_age17"]
BINARY = ["intact", "hsprog", "tchgood", "schsafe", "married_age17"]
# Categorical column -> reference level (odds ratios are relative to it).
CATEGORICAL = {"sex": "M", "race": "Non-Black / Non-Hispanic",
               "region_age17": "South", "urban_rural_age17": "Urban"}
# Columns missing for more than this share get a 0/1 "was missing" column;
# rarer gaps are only imputed (a handful of cases cannot support a coefficient).
INDICATOR_THRESHOLD = 0.01
# Lasso penalty strengths searched (alpha = 1/C; larger = more coefficients set to zero).
PENALTY_GRID = np.logspace(-2, 3, 31)

# Cumulative predictor blocks: how much does each group add?
BLOCKS = [
    ("Demographics", ["sex", "race", "age97"]),
    ("+ Family background", ["father_educ_years", "mother_educ_years", "log_parinc",
                             "intact", "sibsz", "region_age17", "urban_rural_age17"]),
    ("+ School & ability", ["asvab_mv_pct", "grades8th", "gpa", "hsprog",
                            "tchgood", "schsafe"]),
    ("+ Peers & behavior", ["peers_college_ord", "delinq", "married_age17",
                            "res_children_age17"]),
]

LABELS = {
    "age97": "Age in 1997 (+1 SD)",
    "father_educ_years": "Father's education (+1 SD)",
    "mother_educ_years": "Mother's education (+1 SD)",
    "log_parinc": "Parents' income, log (+1 SD)",
    "sibsz": "Number of siblings (+1 SD)",
    "asvab_mv_pct": "ASVAB percentile (+1 SD)",
    "grades8th": "8th-grade grades (+1 SD)",
    "gpa": "High-school GPA (+1 SD)",
    "peers_college_ord": "Peers planning college (+1 SD)",
    "delinq": "Delinquency index (+1 SD)",
    "res_children_age17": "Children by 17 (+1 SD)",
    "intact": "Lives with both parents",
    "hsprog": "College-prep high school",
    "tchgood": "Agrees teachers are good",
    "schsafe": "Agrees school is safe",
    "married_age17": "Married by 17",
    "sex_F": "Female (vs. male)",
    "race_Black": "Black (vs. non-Black, non-Hispanic)",
    "race_Hispanic": "Hispanic (vs. non-Black, non-Hispanic)",
    "race_Mixed Race (Non-Hispanic)": "Mixed race (vs. non-Black, non-Hispanic)",
    "region_age17_North Central": "North Central (vs. South)",
    "region_age17_Northeast": "Northeast (vs. South)",
    "region_age17_West": "West (vs. South)",
    "region_age17_Missing": "Region missing (vs. South)",
    "urban_rural_age17_Rural": "Rural (vs. urban)",
    "urban_rural_age17_Missing": "Urban/rural missing (vs. urban)",
}

# Static report figures: light surface, reference categorical palette.
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]


# --------------------------------------------------------------------------
# scikit-learn compatibility: 1.10 replaced C/penalty with alpha/l1_ratio.
# --------------------------------------------------------------------------
NEW_API = "alpha" in inspect.signature(LogisticRegression).parameters


def plain_logistic():
    """Unpenalized logistic regression."""
    if NEW_API:
        return LogisticRegression(alpha=0.0, max_iter=5000)
    return LogisticRegression(penalty=None, max_iter=5000)


def lasso_logistic_cv(seed):
    """Lasso logistic regression, penalty tuned by inner 5-fold CV on log loss."""
    inner = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed + 1)
    strengths = PENALTY_GRID  # alpha = 1 / C
    if NEW_API:
        return LogisticRegressionCV(alphas=strengths, l1_ratios=(1.0,), cv=inner,
                                    solver="saga", scoring="neg_log_loss",
                                    max_iter=20000, random_state=seed)
    return LogisticRegressionCV(Cs=1 / strengths, penalty="l1", cv=inner,
                                solver="saga", scoring="neg_log_loss",
                                max_iter=20000, random_state=seed)


def lasso_at(strength, seed):
    if NEW_API:
        return LogisticRegression(alpha=strength, l1_ratio=1.0, solver="saga",
                                  max_iter=20000, random_state=seed)
    return LogisticRegression(C=1 / strength, penalty="l1", solver="saga",
                              max_iter=20000, random_state=seed)


def chosen_strength(model):
    if NEW_API:
        return float(np.ravel(model.alpha_)[0])
    return float(1 / np.ravel(model.C_)[0])


# --------------------------------------------------------------------------
# Data and preprocessing
# --------------------------------------------------------------------------
def load(path):
    df = pd.read_csv(path)
    required = {"id", OUTCOME, "parinc", *CONTINUOUS, *BINARY, *CATEGORICAL} - {"log_parinc"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns {missing}; run clean_nlsy97.py first.")
    if df[OUTCOME].isna().any() or not df[OUTCOME].isin([0, 1]).all():
        raise ValueError(f"{OUTCOME} must be observed and coded 0/1.")
    # Income is right-skewed (max ~$425k, 63 zeros); log1p keeps the zeros.
    df["log_parinc"] = np.log1p(df["parinc"])
    for column in CATEGORICAL:
        df[column] = df[column].astype(object).where(df[column].notna(), np.nan)
    return df


def indicator_columns(df, columns):
    return [c for c in columns if df[c].isna().mean() > INDICATOR_THRESHOLD]


def make_preprocessor(columns, indicator_cols, scale=True):
    """Impute, flag missingness and encode; fitted inside each training fold."""
    cont = [c for c in CONTINUOUS if c in columns]
    binary = [c for c in BINARY if c in columns]
    cats = [c for c in CATEGORICAL if c in columns]
    flags = [c for c in indicator_cols if c in columns]
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    parts = [("cont", Pipeline(steps), cont),
             ("bin", SimpleImputer(strategy="most_frequent"), binary)]
    if flags:
        parts.append(("miss", MissingIndicator(features="all"), flags))
    if cats:
        encoder = OneHotEncoder(drop=[CATEGORICAL[c] for c in cats],
                                handle_unknown="ignore", sparse_output=False)
        parts.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", encoder)]), cats))
    return ColumnTransformer([p for p in parts if p[2]], verbose_feature_names_out=False)


def clean_name(name):
    return name.replace("missingindicator_", "missing_")


# --------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------
def make_folds(df, seed):
    folds = np.zeros(len(df), dtype=int)
    splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(splitter.split(df, df[OUTCOME]), start=1):
        folds[test] = k
    return pd.Series(folds, index=df.index, name="fold")


def cross_validate(df, folds, columns, indicator_cols, model_factory):
    """Out-of-fold probabilities; every preprocessing step is fit on training folds only."""
    pred = pd.Series(np.nan, index=df.index)
    strengths = []
    for k in range(1, N_FOLDS + 1):
        train, test = folds != k, folds == k
        pipe = Pipeline([("prep", make_preprocessor(columns, indicator_cols)),
                         ("model", model_factory())])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)  # unseen-category notice
            pipe.fit(df.loc[train, columns], df.loc[train, OUTCOME])
            pred[test] = pipe.predict_proba(df.loc[test, columns])[:, 1]
        if isinstance(pipe["model"], LogisticRegressionCV):
            strengths.append(chosen_strength(pipe["model"]))
    return pred, strengths


def fold_metrics(y, p, folds):
    rows = []
    for k in range(1, N_FOLDS + 1):
        m = folds == k
        rows.append({"auc": roc_auc_score(y[m], p[m]), "log_loss": log_loss(y[m], p[m]),
                     "brier": brier_score_loss(y[m], p[m]),
                     "accuracy": accuracy_score(y[m], p[m] >= 0.5)})
    table = pd.DataFrame(rows)
    return table.mean(), table.std(ddof=1)


# --------------------------------------------------------------------------
# Odds ratios for interpretation
# --------------------------------------------------------------------------
def standardize(df):
    """Scale continuous predictors by their observed full-sample mean and SD, so both
    the imputed and complete-case odds ratios are 'per 1 SD' on the same scale."""
    out = df.copy()
    for c in CONTINUOUS:
        out[c] = (out[c] - out[c].mean()) / out[c].std()
    return out


def logit_table(df, columns, indicator_cols):
    prep = make_preprocessor(columns, indicator_cols, scale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        X = prep.fit_transform(df[columns])
    names = [clean_name(n) for n in prep.get_feature_names_out()]
    X = sm.add_constant(pd.DataFrame(X, columns=names, index=df.index).astype(float))
    fit = sm.Logit(df[OUTCOME].astype(float), X).fit(disp=False, maxiter=200)
    ci = fit.conf_int()
    return pd.DataFrame({"or": np.exp(fit.params), "lo": np.exp(ci[0]), "hi": np.exp(ci[1]),
                         "p": fit.pvalues}).drop(index="const"), int(fit.nobs)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def rate_table(df, groups):
    g = df.groupby(groups, observed=True)[OUTCOME]
    t = pd.DataFrame({"rate": g.mean(), "n": g.size()})
    se = np.sqrt(t["rate"] * (1 - t["rate"]) / t["n"])
    t["lo"], t["hi"] = t["rate"] - 1.96 * se, t["rate"] + 1.96 * se
    return t


def fig_completion_rates(df, path):
    overall = df[OUTCOME].mean()
    panels = [
        ("ASVAB percentile", pd.cut(df["asvab_mv_pct"], [-0.1, 20, 40, 60, 80, 100],
                                    labels=["0-20", "20-40", "40-60", "60-80", "80-100"])),
        ("High-school GPA", pd.cut(df["gpa"], [-0.1, 2, 2.5, 3, 3.5, 4.01],
                                   labels=["<2.0", "2.0-2.5", "2.5-3.0", "3.0-3.5", "3.5-4.0"])),
        ("Mother's education (years)", pd.cut(df["mother_educ_years"], [0, 11, 12, 15, 30],
                                              labels=["<12", "12", "13-15", "16+"])),
        ("Parents' income quintile", pd.qcut(df["parinc"], 5,
                                             labels=["Q1", "Q2", "Q3", "Q4", "Q5"])),
        ("Peers planning college", df["peers_college_ord"].map(
            {0: "<10%", 1: "25%", 2: "50%", 3: "75%", 4: ">90%"})),
        ("Race and sex", df["race"].replace({"Non-Black / Non-Hispanic": "Other",
                                             "Hispanic": "Hisp.",
                                             "Mixed Race (Non-Hispanic)": "Mixed"})
         + "\n" + df["sex"]),
    ]
    order_rs = [f"{r}\n{s}" for r in ["Other", "Black", "Hisp.", "Mixed"] for s in ["F", "M"]]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True)
    for ax, (title, grouping) in zip(axes.flat, panels):
        t = rate_table(df.assign(_g=grouping), "_g")
        if title == "Race and sex":
            t = t.reindex([o for o in order_rs if o in t.index])
        elif title == "Peers planning college":
            t = t.reindex(["<10%", "25%", "50%", "75%", ">90%"])
        x = np.arange(len(t))
        ax.bar(x, t["rate"], width=0.7, color=SERIES[0], edgecolor="white", linewidth=1)
        ax.errorbar(x, t["rate"], yerr=[t["rate"] - t["lo"], t["hi"] - t["rate"]],
                    fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        ax.axhline(overall, color=INK_2, linestyle="--", linewidth=1)
        ax.set_xticks(x, [f"{g}\n{n:,}" for g, n in zip(t.index, t["n"])], fontsize=7)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        style_axes(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Completed college by 25", fontsize=8.5, color=INK)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    fig.suptitle("College completion by age 25 rises steeply with ability, grades, "
                 "family background and peers", fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, f"Bars: share completing college (95% CI); number under each label = people "
             f"in the group. Dashed line: overall rate ({overall:.0%}). People missing the variable "
             "are left out of that panel. Other = non-Black, non-Hispanic.",
             fontsize=7, color=INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_odds_ratios(table, n_imp, n_cc, path):
    t = table.dropna(subset=["or_imputed"]).sort_values("or_imputed")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7.2, 0.27 * len(t) + 1.4))
    series = [("imputed", f"All {n_imp:,} people (median imputation + missing flags)", -0.15),
              ("complete", f"Complete cases only (n = {n_cc:,})", 0.15)]
    for (key, label, dy), color in zip(series, SERIES[:2]):
        ok = t[f"or_{key}"].notna()
        ax.errorbar(t.loc[ok, f"or_{key}"], y[ok.values] + dy,
                    xerr=[t.loc[ok, f"or_{key}"] - t.loc[ok, f"lo_{key}"],
                          t.loc[ok, f"hi_{key}"] - t.loc[ok, f"or_{key}"]],
                    fmt="o", color=color, ecolor=color, elinewidth=1.2, markersize=4.5,
                    markeredgecolor="white", markeredgewidth=0.8, label=label)
    ax.axvline(1, color=INK_2, linewidth=1)
    ax.set_xscale("log")
    lo = min(t["lo_imputed"].min(), t["lo_complete"].min())
    hi = max(t["hi_imputed"].max(), t["hi_complete"].max())
    ticks = [v for v in [0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8] if lo / 1.5 <= v <= hi * 1.5]
    ax.set_xlim(lo / 1.15, hi * 1.15)
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(y, [LABELS.get(i, i) for i in t.index], fontsize=7.5, color=INK)
    lasso_zero = t["lasso_coef"].eq(0)
    for tick, zero in zip(ax.get_yticklabels(), lasso_zero):
        if zero:
            tick.set_color(INK_2)
            tick.set_fontstyle("italic")
    ax.set_xlabel("Adjusted odds ratio of completing college by 25 (log scale, 95% CI)",
                  fontsize=8.5, color=INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, fontsize=7.5, frameon=False)
    fig.suptitle("Adjusted odds of completing college by 25",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Continuous predictors: per 1 SD increase. Grey italic labels: "
             "coefficient set to zero by the cross-validated lasso.", fontsize=7, color=INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_performance(y, block_preds, final_pred, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
    for (name, p), color in zip(block_preds.items(), SERIES):
        fpr, tpr, _ = roc_curve(y, p)
        ax1.plot(fpr, tpr, color=color, linewidth=2,
                 label=f"{name} (AUC {roc_auc_score(y, p):.2f})")
    ax1.plot([0, 1], [0, 1], color=INK_2, linestyle="--", linewidth=1)
    ax1.set_xlabel("False positive rate", fontsize=8.5, color=INK)
    ax1.set_ylabel("True positive rate", fontsize=8.5, color=INK)
    ax1.set_title("Adding predictor groups (cumulative), out-of-fold ROC",
                  fontsize=9.5, color=INK, loc="left")
    ax1.legend(loc="lower right", fontsize=7.5, frameon=False)
    style_axes(ax1)

    bins = pd.qcut(final_pred, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"p": final_pred, "y": y, "bin": bins}).groupby("bin").mean()
    ax2.plot([0, 1], [0, 1], color=INK_2, linestyle="--", linewidth=1)
    ax2.plot(cal["p"], cal["y"], color=SERIES[0], linewidth=2, marker="o", markersize=6,
             markeredgecolor="white", markeredgewidth=1)
    ax2.set_xlabel("Predicted probability (decile mean)", fontsize=8.5, color=INK)
    ax2.set_ylabel("Observed completion rate", fontsize=8.5, color=INK)
    ax2.set_title("Calibration of the full lasso model", fontsize=9.5, color=INK, loc="left")
    style_axes(ax2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "cleaned" / "nlsy97_cleaned.csv")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "lasso_logistic_output")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    df = load(args.input).reset_index(drop=True)
    y = df[OUTCOME].to_numpy()
    predictors = CONTINUOUS + BINARY + list(CATEGORICAL)
    flags = indicator_columns(df, CONTINUOUS + BINARY)
    folds = make_folds(df, args.seed)
    pd.DataFrame({"id": df["id"], "fold": folds}).to_csv(SCRIPT_DIR / "cv_folds.csv", index=False)

    # 1. Model comparison on identical outer folds.
    base = pd.Series(np.nan, index=df.index)
    for k in range(1, N_FOLDS + 1):
        base[folds == k] = y[folds != k].mean()
    preds = {"Baseline (training-fold completion rate)": base}
    preds["Logistic regression, all predictors"], _ = cross_validate(
        df, folds, predictors, flags, plain_logistic)
    preds["Lasso logistic regression (CV-tuned)"], fold_strengths = cross_validate(
        df, folds, predictors, flags, lambda: lasso_logistic_cv(args.seed))
    perf = []
    for name, p in preds.items():
        mean, sd = fold_metrics(y, p.to_numpy(), folds.to_numpy())
        perf.append({"model": name, **{f"{m}_mean": mean[m] for m in mean.index},
                     **{f"{m}_sd": sd[m] for m in sd.index}})
    perf = pd.DataFrame(perf)
    perf.round(4).to_csv(out / "model_performance.csv", index=False)
    pd.DataFrame({"id": df["id"], "fold": folds, OUTCOME: y,
                  **{n: p for n, p in preds.items() if not n.startswith("Baseline")}}
                 ).to_csv(out / "cv_predictions.csv", index=False)

    # 2. What does each group of predictors add?
    block_preds, used, block_rows = {}, [], []
    for name, cols in BLOCKS:
        used = used + cols
        p, _ = cross_validate(df, folds, list(used), flags, plain_logistic)
        block_preds[name] = p.to_numpy()
        mean, sd = fold_metrics(y, p.to_numpy(), folds.to_numpy())
        block_rows.append({"predictors": name, "n_variables": len(used),
                           "auc_mean": mean["auc"], "auc_sd": sd["auc"],
                           "log_loss_mean": mean["log_loss"]})
    blocks = pd.DataFrame(block_rows)
    blocks.round(4).to_csv(out / "predictor_blocks.csv", index=False)

    # 3. Interpretation: lasso on all data at the median CV-chosen strength,
    #    and unpenalized odds ratios (imputed and complete-case).
    strength = float(np.median(fold_strengths))
    lasso = Pipeline([("prep", make_preprocessor(predictors, flags)),
                      ("model", lasso_at(strength, args.seed))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        lasso.fit(df[predictors], y)
    lasso_coef = pd.Series(lasso["model"].coef_.ravel(),
                           index=[clean_name(n) for n in lasso["prep"].get_feature_names_out()])

    z = standardize(df)
    imputed, n_imp = logit_table(z, predictors, flags)
    complete_rows = z[predictors].notna().all(axis=1)
    complete, n_cc = logit_table(z.loc[complete_rows], predictors, [])
    table = imputed.add_suffix("_imputed").join(complete.add_suffix("_complete"), how="left")
    table["lasso_coef"] = lasso_coef.reindex(table.index)
    table.insert(0, "label", [LABELS.get(i, i) for i in table.index])
    table.round(4).to_csv(out / "odds_ratios.csv", index_label="term")

    # 4. Figures.
    fig_completion_rates(df, out / "fig1_completion_rates.png")
    fig_odds_ratios(table[~table.index.str.startswith("missing_")], n_imp, n_cc,
                    out / "fig2_odds_ratios.png")
    fig_performance(y, block_preds, preds["Lasso logistic regression (CV-tuned)"].to_numpy(),
                    out / "fig3_model_performance.png")

    # 5. Written summary.
    write_summary(out / "q1_summary.txt", df, perf, blocks, table, strength,
                  fold_strengths, n_imp, n_cc, flags)
    print((out / "q1_summary.txt").read_text())


def write_summary(path, df, perf, blocks, table, strength, fold_strengths, n_imp, n_cc, flags):
    main_terms = table[~table.index.str.startswith("missing_")]
    sig = main_terms[main_terms["p_imputed"] < 0.05].sort_values("or_imputed", ascending=False)
    zeroed = main_terms.index[main_terms["lasso_coef"].eq(0)]
    miss = table[table.index.str.startswith("missing_")]
    lines = [
        "QUESTION 1: WHO COMPLETES COLLEGE BY AGE 25? (logistic regression half)",
        "=" * 72, "",
        f"Sample: {len(df):,} people; {df[OUTCOME].sum():,} ({df[OUTCOME].mean():.1%}) completed college by 25.",
        f"Complete cases (no missing predictor): {n_cc:,}. Main models keep everyone: missing",
        "values are median/mode-imputed inside each training fold, a 0/1 'was missing' column",
        f"is added for predictors missing in >{INDICATOR_THRESHOLD:.0%} of rows ({', '.join(flags)}),",
        "and missing region / urban-rural is its own category.", "",
        f"Cross-validation: {N_FOLDS} stratified folds (seed {SEED}), saved to Part 1 (Renuka & Navya)/cv_folds.csv.",
        "Use the same folds for the random forest / boosting half so results are comparable.", "",
        "MODEL PERFORMANCE (mean +/- SD over the 5 held-out folds)",
    ]
    for _, r in perf.iterrows():
        lines.append(f"  {r['model']:<42} AUC {r['auc_mean']:.3f} +/- {r['auc_sd']:.3f}   "
                     f"log loss {r['log_loss_mean']:.3f}   Brier {r['brier_mean']:.3f}   "
                     f"accuracy {r['accuracy_mean']:.3f}")
    edge = [s for s in fold_strengths if np.isclose(s, PENALTY_GRID[[0, -1]]).any()]
    if edge:
        lines += ["", "WARNING: a fold chose a penalty at the edge of PENALTY_GRID; widen the grid."]
    lines += ["", f"Lasso penalty (alpha = 1/C) chosen per fold: "
              + ", ".join(f"{s:.4g}" for s in fold_strengths) + f"; median {strength:.4g} used for the full-data fit.",
              f"Lasso set {len(zeroed)} of {len(main_terms)} terms to zero: "
              + (", ".join(LABELS.get(t, t) for t in zeroed) or "none") + ".",
              "", "WHAT EACH GROUP OF PREDICTORS ADDS (cumulative, unpenalized logistic, CV AUC)"]
    for _, r in blocks.iterrows():
        lines.append(f"  {r['predictors']:<24} {r['n_variables']:>2} variables   AUC {r['auc_mean']:.3f} +/- {r['auc_sd']:.3f}")
    lines += ["", "ADJUSTED ODDS RATIOS, p < 0.05 (all people; continuous = per 1 SD)",
              "  Complete-case estimate in brackets."]
    for term, r in sig.iterrows():
        cc = f"[{r['or_complete']:.2f}]" if pd.notna(r["or_complete"]) else "[n/a]"
        lines.append(f"  {LABELS.get(term, term):<44} OR {r['or_imputed']:.2f} "
                     f"({r['lo_imputed']:.2f}-{r['hi_imputed']:.2f})  {cc}")
    lines += ["", "MISSING-VALUE FLAGS (OR for 'was missing' vs. observed, after imputation)"]
    for term, r in miss.iterrows():
        lines.append(f"  {term:<44} OR {r['or_imputed']:.2f} ({r['lo_imputed']:.2f}-{r['hi_imputed']:.2f}), p = {r['p_imputed']:.3f}")
    lines += ["", "NOTES FOR THE REPORT",
              "- These are associations, not causal effects: Question 1 is descriptive/predictive.",
              "- Odds ratios hold all other predictors fixed, so correlated predictors (GPA, ASVAB,",
              "  8th-grade grades; parents' education and income) share credit. The lasso shows which",
              "  ones still add information once the others are known.",
              "- Confidence intervals treat the single imputation as known, so they are slightly too",
              "  narrow; the complete-case estimates are a check on that.",
              "- The mixed-race group is small (75 people), so its odds ratio is imprecise.",
              "- Performance metrics are out-of-fold: every imputation, scaling and penalty choice was",
              "  fit on training folds only."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
