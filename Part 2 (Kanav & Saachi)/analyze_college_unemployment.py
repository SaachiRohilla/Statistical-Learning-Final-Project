#!/usr/bin/env python3
"""Analyze college completion and subsequent unemployment in NLSY97 data.

The estimand is the average difference in the proportion of observed weeks
unemployed if everyone had versus had not completed college by age 25.
Identification requires consistency, positivity, and no unmeasured confounding
after adjustment for the pre-college covariates listed in COVARIATES.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stat486-matplotlib-cache")
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy.linalg import qr
from scipy.stats import norm
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TREATMENT = "compcoll_age25"
OUTCOME = "prop_Unemployed"
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
NUMERIC_COVARIATES = [
    "age97",
    "father_educ_years",
    "mother_educ_years",
    "parinc",
    "intact",
    "sibsz",
    "asvab_mv_pct",
    "grades8th",
    "hsprog",
    "gpa",
    "delinq",
    "tchgood",
    "schsafe",
    "res_children_age17",
]
CATEGORICAL_COVARIATES = [
    "sex",
    "race",
    "region_age17",
    "urban_rural_age17",
    "peers_aspiration_college",
    "marstat_age17",
]
COVARIATES = NUMERIC_COVARIATES + CATEGORICAL_COVARIATES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate the association/effect of college completion on unemployment."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_DIR / "stat486_nlsy97_employment(1).csv",
        help="Input CSV path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "analysis_output",
        help="Directory for figures and result tables.",
    )
    parser.add_argument("--seed", type=int, default=486)
    return parser.parse_args()


def load_and_validate(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["NA"])
    required = {TREATMENT, OUTCOME, *COVARIATES}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not set(df[TREATMENT].dropna().unique()).issubset({0, 1}):
        raise ValueError(f"{TREATMENT} must be coded 0/1.")
    observed_y = df[OUTCOME].dropna()
    if not observed_y.between(0, 1).all():
        raise ValueError(f"{OUTCOME} must be between 0 and 1.")
    return df.loc[df[TREATMENT].notna() & df[OUTCOME].notna()].copy()


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore", drop="first", sparse_output=False
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_COVARIATES),
            ("categorical", categorical, CATEGORICAL_COVARIATES),
        ],
        verbose_feature_names_out=False,
    )


def estimate_row(
    method: str, estimate: float, se: float, n: int
) -> dict[str, float | int | str]:
    z = estimate / se
    return {
        "method": method,
        "estimate": estimate,
        "std_error": se,
        "ci_low": estimate - 1.96 * se,
        "ci_high": estimate + 1.96 * se,
        "p_two_sided": 2 * norm.sf(abs(z)),
        "p_negative_one_sided": norm.cdf(z),
        "n": n,
    }


def weighted_moments(
    x: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    weights = weights / weights.sum()
    mean = np.sum(x * weights[:, None], axis=0)
    var = np.sum(weights[:, None] * (x - mean) ** 2, axis=0)
    return mean, var


def standardized_differences(
    x: np.ndarray, treatment: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    if weights is None:
        weights = np.ones(len(treatment))
    m1, v1 = weighted_moments(x[treatment == 1], weights[treatment == 1])
    m0, v0 = weighted_moments(x[treatment == 0], weights[treatment == 0])
    denominator = np.sqrt((v1 + v0) / 2)
    return np.divide(
        m1 - m0,
        denominator,
        out=np.zeros_like(m1, dtype=float),
        where=denominator > 1e-12,
    )


def cross_fitted_aipw(
    x: pd.DataFrame,
    treatment: np.ndarray,
    outcome: np.ndarray,
    seed: int,
) -> tuple[float, float]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    propensity = np.empty(len(outcome))
    mu1 = np.empty(len(outcome))
    mu0 = np.empty(len(outcome))

    for train, test in splitter.split(x, treatment):
        prep = make_preprocessor()
        x_train = prep.fit_transform(x.iloc[train])
        x_test = prep.transform(x.iloc[test])

        ps_model = LogisticRegression(max_iter=3000)
        ps_model.fit(x_train, treatment[train])
        propensity[test] = ps_model.predict_proba(x_test)[:, 1]

        model1 = Ridge(alpha=10.0).fit(
            x_train[treatment[train] == 1], outcome[train][treatment[train] == 1]
        )
        model0 = Ridge(alpha=10.0).fit(
            x_train[treatment[train] == 0], outcome[train][treatment[train] == 0]
        )
        mu1[test] = model1.predict(x_test)
        mu0[test] = model0.predict(x_test)

    propensity = np.clip(propensity, 0.05, 0.95)
    score = (
        mu1
        - mu0
        + treatment * (outcome - mu1) / propensity
        - (1 - treatment) * (outcome - mu0) / (1 - propensity)
    )
    return float(score.mean()), float(score.std(ddof=1) / np.sqrt(len(score)))


def fit_models(
    df: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    x_frame = df[COVARIATES]
    treatment = df[TREATMENT].astype(int).to_numpy()
    outcome = df[OUTCOME].to_numpy()
    n = len(df)
    rows: list[dict[str, float | int | str]] = []

    y1, y0 = outcome[treatment == 1], outcome[treatment == 0]
    crude = y1.mean() - y0.mean()
    crude_se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    rows.append(estimate_row("Crude difference", crude, crude_se, n))

    preprocessor = make_preprocessor()
    x_cov = preprocessor.fit_transform(x_frame)
    feature_names = preprocessor.get_feature_names_out().tolist()

    # Keep intercept and treatment, then retain a full-rank subset of nuisance
    # columns. Some survey response categories encode the same non-interview
    # status and would otherwise make the OLS design exactly rank-deficient.
    base = np.column_stack([np.ones(n), treatment])
    base_q, _ = np.linalg.qr(base)
    cov_residual = x_cov - base_q @ (base_q.T @ x_cov)
    _, r_matrix, pivots = qr(cov_residual, mode="economic", pivoting=True)
    tolerance = np.finfo(float).eps * max(cov_residual.shape) * abs(r_matrix[0, 0])
    rank = int(np.sum(np.abs(np.diag(r_matrix)) > tolerance))
    design = np.column_stack([base, x_cov[:, np.sort(pivots[:rank])]])
    ols = sm.OLS(outcome, design).fit(cov_type="HC3")
    rows.append(
        estimate_row(
            "Adjusted OLS (HC3)", float(ols.params[1]), float(ols.bse[1]), n
        )
    )

    ps_pipeline = Pipeline(
        [
            ("preprocess", make_preprocessor()),
            ("model", LogisticRegression(max_iter=3000)),
        ]
    )
    ps_pipeline.fit(x_frame, treatment)
    propensity = ps_pipeline.predict_proba(x_frame)[:, 1]
    overlap_weights = treatment * (1 - propensity) + (1 - treatment) * propensity
    overlap_fit = sm.WLS(
        outcome, sm.add_constant(treatment), weights=overlap_weights
    ).fit(cov_type="HC3")
    rows.append(
        estimate_row(
            "Propensity overlap weighting",
            float(overlap_fit.params[1]),
            float(overlap_fit.bse[1]),
            n,
        )
    )

    aipw_estimate, aipw_se = cross_fitted_aipw(
        x_frame, treatment, outcome, seed
    )
    rows.append(estimate_row("Cross-fitted AIPW", aipw_estimate, aipw_se, n))

    smd_before = standardized_differences(x_cov, treatment)
    smd_after = standardized_differences(
        x_cov, treatment, overlap_weights
    )
    return (
        pd.DataFrame(rows),
        propensity,
        smd_before,
        smd_after,
        feature_names,
    )


def plot_outcome(df: pd.DataFrame, output: Path) -> None:
    labels = {0: "No college degree by 25", 1: "Completed college by 25"}
    plot_df = df.assign(
        completion=df[TREATMENT].map(labels),
        unemployment_pct=100 * df[OUTCOME],
        any_unemployment=(df[OUTCOME] > 0).astype(float),
    )
    order = list(labels.values())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    sns.ecdfplot(
        data=plot_df,
        x="unemployment_pct",
        hue="completion",
        hue_order=order,
        ax=axes[0],
    )
    axes[0].set(xlabel="Observed weeks unemployed (%)", ylabel="Cumulative share")
    axes[0].set_xlim(0, min(50, plot_df["unemployment_pct"].max()))

    sns.barplot(
        data=plot_df,
        x="completion",
        y="unemployment_pct",
        order=order,
        errorbar=("ci", 95),
        capsize=0.15,
        seed=486,
        ax=axes[1],
    )
    axes[1].set(xlabel="", ylabel="Mean observed weeks unemployed (%)")
    axes[1].tick_params(axis="x", rotation=12)

    sns.barplot(
        data=plot_df,
        x="completion",
        y="any_unemployment",
        order=order,
        errorbar=("ci", 95),
        capsize=0.15,
        seed=486,
        ax=axes[2],
    )
    axes[2].set(xlabel="", ylabel="Share with any unemployment", ylim=(0, 1))
    axes[2].tick_params(axis="x", rotation=12)
    fig.suptitle("Unemployment differs by college completion status (unadjusted)")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_propensity(
    treatment: np.ndarray, propensity: np.ndarray, output: Path
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for value, label, color in [
        (0, "No college degree by 25", "#D55E00"),
        (1, "Completed college by 25", "#0072B2"),
    ]:
        sns.histplot(
            propensity[treatment == value],
            bins=np.linspace(0, 1, 31),
            stat="density",
            element="step",
            fill=True,
            alpha=0.30,
            label=label,
            color=color,
            ax=ax,
        )
    ax.set(
        xlabel="Estimated probability of college completion",
        ylabel="Density",
        title="Propensity-score overlap",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_balance(
    before: np.ndarray,
    after: np.ndarray,
    feature_names: list[str],
    output: Path,
) -> None:
    keep = np.argsort(np.abs(before))[-18:]
    balance = pd.DataFrame(
        {
            "feature": [feature_names[i] for i in keep],
            "Before weighting": before[keep],
            "After weighting": after[keep],
        }
    ).melt(id_vars="feature", var_name="stage", value_name="smd")
    balance["feature"] = (
        balance["feature"]
        .str.replace("missingindicator_", "Missing: ", regex=False)
        .str.replace("_", " ")
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(
        data=balance,
        x="smd",
        y="feature",
        hue="stage",
        style="stage",
        s=75,
        ax=ax,
    )
    ax.axvline(-0.1, color="grey", linestyle="--", linewidth=1)
    ax.axvline(0.1, color="grey", linestyle="--", linewidth=1)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(
        xlabel="Standardized mean difference",
        ylabel="",
        title="Covariate balance before and after overlap weighting",
    )
    ax.legend(title="", frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_estimates(results: pd.DataFrame, output: Path) -> None:
    shown = results.iloc[::-1].copy()
    y = np.arange(len(shown))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(
        100 * shown["estimate"],
        y,
        xerr=np.vstack(
            [
                100 * (shown["estimate"] - shown["ci_low"]),
                100 * (shown["ci_high"] - shown["estimate"]),
            ]
        ),
        fmt="o",
        color="#0072B2",
        capsize=4,
    )
    ax.axvline(0, color="black", linewidth=1)
    ax.set(
        yticks=y,
        yticklabels=shown["method"],
        xlabel="Difference in observed weeks unemployed (percentage points)",
        title="Estimated college-completion effect/association with 95% CI",
    )
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    original: pd.DataFrame,
    analysis: pd.DataFrame,
    results: pd.DataFrame,
    propensity: np.ndarray,
    output: Path,
) -> None:
    grouped = analysis.groupby(TREATMENT)[OUTCOME].agg(["count", "mean", "median"])
    overlap_weights = np.where(
        analysis[TREATMENT].to_numpy() == 1, 1 - propensity, propensity
    )
    outside_overlap = np.mean((propensity < 0.05) | (propensity > 0.95))
    lines = [
        "College completion and unemployment analysis",
        "=" * 44,
        f"Rows in source data: {len(original):,}",
        f"Rows with observed treatment and outcome: {len(analysis):,}",
        f"Rows excluded because employment outcome is missing: "
        f"{original[OUTCOME].isna().sum():,}",
        f"College completion rate: {analysis[TREATMENT].mean():.1%}",
        "",
        "Unadjusted outcome summaries",
        grouped.to_string(float_format=lambda value: f"{value:.4f}"),
        "",
        "Effect estimates (negative favors college completion)",
        results.to_string(index=False, float_format=lambda value: f"{value:.6f}"),
        "",
        "Diagnostics",
        f"Estimated propensity range: "
        f"{propensity.min():.3f} to {propensity.max():.3f}",
        f"Share outside propensity range [0.05, 0.95]: {outside_overlap:.1%}",
        f"Largest overlap weight: {overlap_weights.max():.3f}",
        "",
        "Interpretation cautions",
        "- This is observational data. A causal interpretation requires no important "
        "unmeasured confounding, positivity, consistency, and correct timing.",
        "- Confirm that the unemployment follow-up window begins after age 25. If it "
        "includes weeks before college completion, temporal ordering is violated and "
        "the estimates should be described as associations rather than effects.",
        "- All adjustment variables were selected as plausibly pre-college covariates.",
        "- The outcome is zero-heavy and observed over unequal numbers of weeks; "
        "HC3 robust uncertainty and propensity-based sensitivity models are reported.",
        "- Overlap weighting targets respondents with comparable probabilities of "
        "college completion, not the full population. AIPW targets the full sample "
        "and clips propensity scores to [0.05, 0.95] for stability.",
        "- Missing covariates are imputed within each model; missing-outcome rows are "
        "excluded. Attrition may bias results if outcome missingness is informative.",
        "- A negative estimate is evidence of lower unemployment under the assumptions; "
        "it is not proof that college completion caused the difference.",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"font.family": "Arial", "figure.facecolor": "white"})

    original = pd.read_csv(args.input, na_values=["NA"])
    analysis = load_and_validate(args.input)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        warnings.simplefilter("ignore", category=FutureWarning)
        results, propensity, before, after, names = fit_models(analysis, args.seed)

    results.to_csv(args.output_dir / "effect_estimates.csv", index=False)
    plot_outcome(analysis, args.output_dir / "01_outcome_distribution.png")
    plot_propensity(
        analysis[TREATMENT].astype(int).to_numpy(),
        propensity,
        args.output_dir / "02_propensity_overlap.png",
    )
    plot_balance(
        before, after, names, args.output_dir / "03_covariate_balance.png"
    )
    plot_estimates(results, args.output_dir / "04_effect_estimates.png")
    write_summary(
        original,
        analysis,
        results,
        propensity,
        args.output_dir / "analysis_summary.txt",
    )
    print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nOutputs written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
