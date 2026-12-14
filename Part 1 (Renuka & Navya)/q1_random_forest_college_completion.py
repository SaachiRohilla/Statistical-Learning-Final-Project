"""Question 1, flexible-model half: random forest for college completion by 25.

Uses the same data, predictors, imputation and cross-validation folds
(cv_folds.csv) as the lasso logistic regression, so the two are comparable.
Run q1_logistic_college_completion.py first, then, from the project root:
    python "Part 1 (Renuka & Navya)/q1_random_forest_college_completion.py"

Outputs (in random_forest_output/):
    model_performance.csv          random forest vs. lasso on identical folds
    tuning.csv                     settings chosen in each fold
    cv_predictions.csv             out-of-fold predicted probabilities
    importance.csv                 permutation importance on held-out folds
    fig1_importance.png            what the forest relies on (variables and groups)
    fig2_partial_dependence.png    shape of the key effects, forest vs. lasso
    fig3_model_comparison.png      ROC and calibration, forest vs. lasso
    rf_summary.txt                 written summary
"""
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

import q1_logistic_college_completion as q1

OUT = q1.SCRIPT_DIR / "random_forest_output"
LASSO = "Lasso logistic regression (CV-tuned)"
GRID = list(product([1, 5, 15], ["sqrt", 0.33]))  # min leaf size, features per split
N_TREES, N_REPEATS = 500, 10
PREDICTORS = q1.CONTINUOUS + q1.BINARY + list(q1.CATEGORICAL)

NAMES = {
    "age97": "Age in 1997", "father_educ_years": "Father's education",
    "mother_educ_years": "Mother's education", "log_parinc": "Parents' income",
    "sibsz": "Number of siblings", "asvab_mv_pct": "ASVAB percentile",
    "grades8th": "8th-grade grades", "gpa": "High-school GPA",
    "peers_college_ord": "Peers planning college", "delinq": "Delinquency index",
    "res_children_age17": "Children by 17", "intact": "Lives with both parents",
    "hsprog": "College-prep high school", "tchgood": "Teachers are good",
    "schsafe": "School is safe", "married_age17": "Married by 17", "sex": "Sex",
    "race": "Race", "region_age17": "Region", "urban_rural_age17": "Urban / rural",
}
GROUPS = {
    "Academics & ability": ["asvab_mv_pct", "gpa", "grades8th", "hsprog"],
    "Family background": ["father_educ_years", "mother_educ_years", "log_parinc",
                          "intact", "sibsz"],
    "Peers & behavior": ["peers_college_ord", "delinq", "married_age17",
                         "res_children_age17"],
    "Demographics & location": ["sex", "race", "age97", "region_age17",
                                "urban_rural_age17"],
    "School climate": ["tchgood", "schsafe"],
}


def make_pipe(flags, leaf, features, oob=False):
    forest = RandomForestClassifier(
        n_estimators=N_TREES, min_samples_leaf=leaf, max_features=features,
        oob_score=oob, n_jobs=-1, random_state=q1.SEED)
    return Pipeline([("prep", q1.make_preprocessor(PREDICTORS, flags, scale=False)),
                     ("model", forest)])


def tune(X, y, flags):
    """Pick settings by out-of-bag log loss, using the training data only."""
    scores = []
    for leaf, features in GRID:
        pipe = make_pipe(flags, leaf, features, oob=True).fit(X, y)
        p = pipe["model"].oob_decision_function_[:, 1]
        scores.append((log_loss(y, p), leaf, features))
    return min(scores, key=lambda s: s[0])


def permutation_drop(pipe, X, y, columns):
    """Mean drop in AUC when the given columns are shuffled together."""
    rng = np.random.default_rng(q1.SEED)
    base = roc_auc_score(y, pipe.predict_proba(X)[:, 1])
    drops = []
    for _ in range(N_REPEATS):
        shuffled = X.copy()
        order = rng.permutation(len(X))
        for c in columns:
            shuffled[c] = X[c].to_numpy()[order]
        drops.append(base - roc_auc_score(y, pipe.predict_proba(shuffled)[:, 1]))
    return np.mean(drops)


def fig_importance(imp, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), width_ratios=[1.2, 1])
    for ax, kind, title, n in [(ax1, "variable", "Single variables (top 12)", 12),
                               (ax2, "group", "Whole groups shuffled together", 5)]:
        t = imp[imp["type"] == kind].nlargest(n, "auc_drop").iloc[::-1]
        ax.barh([NAMES.get(v, v) for v in t["name"]], t["auc_drop"],
                xerr=t["sd"], color=q1.SERIES[0], error_kw={"ecolor": q1.INK, "lw": 1})
        q1.style_axes(ax)
        ax.grid(False, axis="y")
        ax.grid(axis="x", color=q1.GRID)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlabel("Drop in held-out AUC when shuffled", fontsize=8.5)
    fig.suptitle("Random forest: what predicts college completion", fontsize=11,
                 x=0.01, ha="left")
    fig.text(0.01, 0.01, "Permutation importance, averaged over the 5 held-out folds "
             "(bars: SD across folds).", fontsize=7, color=q1.INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_dependence(df, models, variables, path):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), sharey=True)
    for ax, var in zip(axes.flat, variables):
        raw = df["parinc"] if var == "log_parinc" else df[var]
        grid = np.unique(np.linspace(raw.quantile(0.02), raw.quantile(0.98), 30))
        if var in ("peers_college_ord", "father_educ_years", "mother_educ_years"):
            grid = np.unique(np.round(grid))
        for (label, model), color in zip(models.items(), q1.SERIES[:2]):
            means = []
            for value in grid:
                X = df[PREDICTORS].copy()
                X[var] = np.log1p(value) if var == "log_parinc" else value
                means.append(model.predict_proba(X)[:, 1].mean())
            ax.plot(grid / 1000 if var == "log_parinc" else grid, means,
                    color=color, lw=2, label=label)
        q1.style_axes(ax)
        ax.set_title(NAMES[var] + (" ($1000s)" if var == "log_parinc" else ""),
                     fontsize=9.5, loc="left")
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
    axes[0, 0].legend(fontsize=8, frameon=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted completion", fontsize=8.5)
    fig.suptitle("Partial dependence: average predicted completion as one variable changes",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_comparison(y, preds, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
    for (name, p), color in zip(preds.items(), q1.SERIES[:2]):
        fpr, tpr, _ = roc_curve(y, p)
        ax1.plot(fpr, tpr, color=color, lw=2,
                 label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        cal = pd.DataFrame({"p": p, "y": y, "b": pd.qcut(p, 10, labels=False,
                            duplicates="drop")}).groupby("b").mean()
        ax2.plot(cal["p"], cal["y"], color=color, lw=2, marker="o", label=name)
    for ax in (ax1, ax2):
        ax.plot([0, 1], [0, 1], "--", color=q1.INK_2, lw=1)
        q1.style_axes(ax)
        ax.legend(fontsize=7.5, frameon=False)
    ax1.set_title("Out-of-fold ROC", fontsize=9.5, loc="left")
    ax1.set_xlabel("False positive rate", fontsize=8.5)
    ax1.set_ylabel("True positive rate", fontsize=8.5)
    ax2.set_title("Calibration (deciles)", fontsize=9.5, loc="left")
    ax2.set_xlabel("Predicted probability", fontsize=8.5)
    ax2.set_ylabel("Observed completion rate", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = q1.load(q1.PROJECT_DIR / "cleaned" / "nlsy97_cleaned.csv")
    fold_file = pd.read_csv(q1.SCRIPT_DIR / "cv_folds.csv")
    df = df.merge(fold_file, on="id", validate="one_to_one")
    assert len(df) == len(fold_file), "cv_folds.csv does not match the data"
    folds, y = df["fold"], df[q1.OUTCOME].to_numpy()
    flags = q1.indicator_columns(df, q1.CONTINUOUS + q1.BINARY)

    pred = np.full(len(df), np.nan)
    tuning, drops = [], []
    for k in range(1, q1.N_FOLDS + 1):
        train, test = folds != k, folds == k
        X_tr, y_tr = df.loc[train, PREDICTORS], y[train]
        X_te, y_te = df.loc[test, PREDICTORS], y[test]
        oob, leaf, features = tune(X_tr, y_tr, flags)
        tuning.append({"fold": k, "min_samples_leaf": leaf,
                       "max_features": features, "oob_log_loss": oob})
        pipe = make_pipe(flags, leaf, features).fit(X_tr, y_tr)
        pipe["model"].n_jobs = 1  # much faster for many small predictions
        pred[test] = pipe.predict_proba(X_te)[:, 1]
        for var in PREDICTORS:
            drops.append(("variable", var, k, permutation_drop(pipe, X_te, y_te, [var])))
        for name, cols in GROUPS.items():
            drops.append(("group", name, k, permutation_drop(pipe, X_te, y_te, cols)))
        print(f"fold {k} done", flush=True)

    imp = (pd.DataFrame(drops, columns=["type", "name", "fold", "drop"])
           .groupby(["type", "name"])["drop"].agg(auc_drop="mean", sd="std").reset_index()
           .sort_values(["type", "auc_drop"], ascending=[True, False]))
    imp.round(5).to_csv(OUT / "importance.csv", index=False)
    pd.DataFrame(tuning).to_csv(OUT / "tuning.csv", index=False)

    lasso = pd.read_csv(q1.SCRIPT_DIR / "lasso_logistic_output" / "cv_predictions.csv")
    lasso = df[["id", "fold"]].merge(lasso, on=["id", "fold"], validate="one_to_one")
    assert len(lasso) == len(df), "lasso predictions use different folds"
    preds = {"Random forest": pred, "Lasso logistic": lasso[LASSO].to_numpy()}
    pd.DataFrame({"id": df["id"], "fold": folds, q1.OUTCOME: y,
                  "Random forest": pred}).to_csv(OUT / "cv_predictions.csv", index=False)
    rows = []
    for name, p in preds.items():
        mean, sd = q1.fold_metrics(y, p, folds.to_numpy())
        rows.append({"model": name, **{f"{m}_mean": mean[m] for m in mean.index},
                     **{f"{m}_sd": sd[m] for m in sd.index}})
    perf = pd.DataFrame(rows)
    perf.round(4).to_csv(OUT / "model_performance.csv", index=False)

    # Full-data fits, used only to draw the effect shapes.
    _, leaf, features = tune(df[PREDICTORS], y, flags)
    forest = make_pipe(flags, leaf, features).fit(df[PREDICTORS], y)
    forest["model"].n_jobs = 1
    strength = 3.162  # median CV-chosen penalty, from q1_summary.txt
    linear = Pipeline([("prep", q1.make_preprocessor(PREDICTORS, flags)),
                       ("model", q1.lasso_at(strength, q1.SEED))]).fit(df[PREDICTORS], y)

    top = imp[(imp["type"] == "variable") & imp["name"].isin(q1.CONTINUOUS)]
    top = top.nlargest(6, "auc_drop")["name"].tolist()
    fig_importance(imp, OUT / "fig1_importance.png")
    fig_dependence(df, {"Random forest": forest, "Lasso logistic": linear}, top,
                   OUT / "fig2_partial_dependence.png")
    fig_comparison(y, preds, OUT / "fig3_model_comparison.png")

    text = ["QUESTION 1: RANDOM FOREST vs. LASSO (same 5 folds)", "",
            perf.round(3).T.to_string(header=False), "",
            "Settings chosen per fold (out-of-bag log loss):",
            pd.DataFrame(tuning).round(4).to_string(index=False), "",
            f"Full-data forest: min leaf {leaf}, features per split {features}, {N_TREES} trees.",
            "", "Permutation importance (drop in held-out AUC):",
            imp.round(4).to_string(index=False)]
    (OUT / "rf_summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
