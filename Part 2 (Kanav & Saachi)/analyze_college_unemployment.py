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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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


def bootstrap_linear_effect(
    design: np.ndarray,
    outcome: np.ndarray,
    seed: int,
    repetitions: int = 400,
) -> np.ndarray:
    """Bootstrap the adjusted college coefficient from linear regression."""
    rng = np.random.default_rng(seed)
    effects = np.empty(repetitions)
    for iteration in range(repetitions):
        sample = rng.integers(0, len(outcome), len(outcome))
        coefficients = np.linalg.lstsq(
            design[sample], outcome[sample], rcond=None
        )[0]
        effects[iteration] = coefficients[1]
    return effects


def logistic_any_unemployment(
    x_cov: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    seed: int,
    repetitions: int = 150,
) -> dict[str, float | np.ndarray]:
    """Fit logistic regression for whether any unemployment was observed."""
    any_unemployment = (outcome > 0).astype(int)
    design = np.column_stack([treatment, x_cov])
    design0 = design.copy()
    design1 = design.copy()
    design0[:, 0] = 0
    design1[:, 0] = 1

    model = LogisticRegression(max_iter=3000)
    model.fit(design, any_unemployment)
    adjusted0 = float(model.predict_proba(design0)[:, 1].mean())
    adjusted1 = float(model.predict_proba(design1)[:, 1].mean())

    rng = np.random.default_rng(seed + 1)
    boot0 = np.empty(repetitions)
    boot1 = np.empty(repetitions)
    for iteration in range(repetitions):
        sample = rng.integers(0, len(outcome), len(outcome))
        boot_model = LogisticRegression(max_iter=1000)
        boot_model.fit(design[sample], any_unemployment[sample])
        boot0[iteration] = boot_model.predict_proba(design0)[:, 1].mean()
        boot1[iteration] = boot_model.predict_proba(design1)[:, 1].mean()

    return {
        "observed0": float(any_unemployment[treatment == 0].mean()),
        "observed1": float(any_unemployment[treatment == 1].mean()),
        "adjusted0": adjusted0,
        "adjusted1": adjusted1,
        "boot0": boot0,
        "boot1": boot1,
        "effect": adjusted1 - adjusted0,
        "effect_ci_low": float(np.quantile(boot1 - boot0, 0.025)),
        "effect_ci_high": float(np.quantile(boot1 - boot0, 0.975)),
    }


def random_forest_g_computation(
    x_cov: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    seed: int,
) -> dict[str, float | np.ndarray]:
    """Cross-fitted random-forest predictions under both college statuses."""
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    predicted0 = np.empty(len(outcome))
    predicted1 = np.empty(len(outcome))
    design = np.column_stack([treatment, x_cov])

    for fold, (train, test) in enumerate(splitter.split(design, treatment)):
        model = RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=25,
            max_features=0.7,
            n_jobs=1,
            random_state=seed + fold,
        )
        model.fit(design[train], outcome[train])
        test0 = design[test].copy()
        test1 = design[test].copy()
        test0[:, 0] = 0
        test1[:, 0] = 1
        predicted0[test] = model.predict(test0)
        predicted1[test] = model.predict(test1)

    individual_effects = predicted1 - predicted0
    return {
        "predicted0": float(predicted0.mean()),
        "predicted1": float(predicted1.mean()),
        "effect": float(individual_effects.mean()),
        "individual_effects": individual_effects,
    }


def fit_models(
    df: pd.DataFrame, seed: int
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
    np.ndarray,
    dict[str, float | np.ndarray],
    dict[str, float | np.ndarray],
]:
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
    ols = sm.OLS(outcome, design).fit()
    bootstrap_effects = bootstrap_linear_effect(design, outcome, seed)
    linear_row = estimate_row(
        "Linear regression (bootstrap)",
        float(ols.params[1]),
        float(bootstrap_effects.std(ddof=1)),
        n,
    )
    linear_row["ci_low"], linear_row["ci_high"] = np.quantile(
        bootstrap_effects, [0.025, 0.975]
    )
    rows.append(linear_row)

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

    logistic_results = logistic_any_unemployment(
        x_cov, treatment, outcome, seed
    )
    forest_results = random_forest_g_computation(
        x_cov, treatment, outcome, seed
    )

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
        bootstrap_effects,
        logistic_results,
        forest_results,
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


def plot_bootstrap(bootstrap_effects: np.ndarray, output: Path) -> None:
    estimate = bootstrap_effects.mean()
    ci_low, ci_high = np.quantile(bootstrap_effects, [0.025, 0.975])
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(100 * bootstrap_effects, bins=30, color="#0072B2", ax=ax)
    ax.axvline(100 * estimate, color="#D55E00", linewidth=2, label="Mean estimate")
    ax.axvline(100 * ci_low, color="black", linestyle="--", label="95% interval")
    ax.axvline(100 * ci_high, color="black", linestyle="--")
    ax.axvline(0, color="grey", linewidth=1)
    ax.set(
        xlabel="Adjusted college coefficient (percentage points)",
        ylabel="Number of bootstrap samples",
        title="Bootstrap results for adjusted linear regression",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_logistic_any(
    results: dict[str, float | np.ndarray], output: Path
) -> None:
    labels = ["No college degree by 25", "Completed college by 25"]
    adjusted = 100 * np.array([results["adjusted0"], results["adjusted1"]], dtype=float)
    observed = 100 * np.array([results["observed0"], results["observed1"]], dtype=float)
    boot0 = np.asarray(results["boot0"], dtype=float)
    boot1 = np.asarray(results["boot1"], dtype=float)
    intervals = 100 * np.array(
        [
            np.quantile(boot0, [0.025, 0.975]),
            np.quantile(boot1, [0.025, 0.975]),
        ]
    )
    errors = np.vstack([adjusted - intervals[:, 0], intervals[:, 1] - adjusted])

    fig, ax = plt.subplots(figsize=(8, 5))
    positions = np.arange(2)
    ax.bar(
        positions,
        adjusted,
        color=["#D55E00", "#0072B2"],
        alpha=0.75,
        label="Logistic-regression adjusted",
    )
    ax.errorbar(
        positions,
        adjusted,
        yerr=errors,
        fmt="none",
        color="black",
        capsize=5,
    )
    ax.scatter(
        positions,
        observed,
        color="black",
        marker="D",
        s=45,
        label="Observed",
        zorder=3,
    )
    ax.set(
        xticks=positions,
        xticklabels=labels,
        ylabel="Probability of any unemployment (%)",
        title="Logistic regression: probability of any unemployment",
        ylim=(0, 100),
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_random_forest(
    results: dict[str, float | np.ndarray], output: Path
) -> None:
    labels = ["Set college completion to 0", "Set college completion to 1"]
    predictions = 100 * np.array(
        [results["predicted0"], results["predicted1"]], dtype=float
    )
    effect = 100 * float(results["effect"])

    fig, ax = plt.subplots(figsize=(8, 5))
    positions = np.arange(2)
    ax.bar(positions, predictions, color=["#D55E00", "#0072B2"], alpha=0.75)
    ax.set(
        xticks=positions,
        xticklabels=labels,
        ylabel="Predicted observed weeks unemployed (%)",
        title="Random-forest sensitivity analysis",
        ylim=(0, predictions.max() * 1.25),
    )
    ax.text(
        0.5,
        0.95,
        f"Predicted difference: {effect:.2f} percentage points",
        ha="center",
        va="top",
        transform=ax.transAxes,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    original: pd.DataFrame,
    analysis: pd.DataFrame,
    results: pd.DataFrame,
    propensity: np.ndarray,
    logistic_results: dict[str, float | np.ndarray],
    forest_results: dict[str, float | np.ndarray],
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
        "Logistic regression for any unemployment",
        f"Adjusted probability without college completion: "
        f"{float(logistic_results['adjusted0']):.1%}",
        f"Adjusted probability with college completion: "
        f"{float(logistic_results['adjusted1']):.1%}",
        f"Adjusted probability difference: "
        f"{float(logistic_results['effect']):.1%} "
        f"(95% bootstrap interval "
        f"{float(logistic_results['effect_ci_low']):.1%} to "
        f"{float(logistic_results['effect_ci_high']):.1%})",
        "",
        "Random-forest sensitivity analysis",
        f"Predicted mean without college completion: "
        f"{float(forest_results['predicted0']):.2%}",
        f"Predicted mean with college completion: "
        f"{float(forest_results['predicted1']):.2%}",
        f"Predicted difference: {float(forest_results['effect']):.2%}",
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
        "bootstrap uncertainty and propensity-based sensitivity models are reported.",
        "- Overlap weighting targets respondents with comparable probabilities of "
        "college completion, not the full population.",
        "- Random forests are predictive models, not automatic causal estimators. "
        "That analysis is included only as a nonlinear sensitivity check.",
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
        (
            results,
            propensity,
            before,
            after,
            names,
            bootstrap_effects,
            logistic_results,
            forest_results,
        ) = fit_models(analysis, args.seed)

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
    plot_bootstrap(
        bootstrap_effects,
        args.output_dir / "05_bootstrap_linear_regression.png",
    )
    plot_logistic_any(
        logistic_results,
        args.output_dir / "06_logistic_any_unemployment.png",
    )
    plot_random_forest(
        forest_results,
        args.output_dir / "07_random_forest_sensitivity.png",
    )
    write_summary(
        original,
        analysis,
        results,
        propensity,
        logistic_results,
        forest_results,
        args.output_dir / "analysis_summary.txt",
    )
    print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nOutputs written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
