"""Clean the STAT486 NLSY97 course CSV without fitting models or imputing data.

Requires: Python 3.9+, pandas, numpy (pip install pandas numpy).
Run:
    python clean_nlsy97.py "stat486_nlsy97_employment(1).csv" --output-dir cleaned

Blank cells in the outputs represent missing values. The original is never edited.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


COLUMN_NAMES = {
    "ID": "id", "sex": "sex", "DOB": "dob", "age97": "age97",
    "compcoll_age25": "compcoll_age25", "race": "race",
    "father_educ_years": "father_educ_years",
    "mother_educ_years": "mother_educ_years", "parinc": "parinc",
    "intact": "intact", "sibsz": "sibsz", "region_age17": "region_age17",
    "urban_rural_age17": "urban_rural_age17", "asvab_mv_pct": "asvab_mv_pct",
    "grades8th": "grades8th", "hsprog": "hsprog", "gpa": "gpa",
    "peers_aspiration_college": "peers_aspiration_college", "delinq": "delinq",
    "tchgood": "tchgood", "schsafe": "schsafe", "marstat_age17": "marstat_age17",
    "res_children_age17": "res_children_age17",
    "weeks_Unemployed": "weeks_unemployed",
    "weeks_Out of labor force": "weeks_out_of_labor_force",
    "weeks_Employed": "weeks_employed",
    "weeks_Not working (unclear if unemployed or NILF)": "weeks_not_working_unclear",
    "weeks_Active military": "weeks_active_military",
    "prop_Unemployed": "prop_unemployed",
    "prop_Out of labor force": "prop_out_of_labor_force",
    "prop_Employed": "prop_employed",
    "prop_Not working (unclear if unemployed or NILF)": "prop_not_working_unclear",
    "prop_Active military": "prop_active_military",
}

CATEGORICAL = ["sex", "race", "region_age17", "urban_rural_age17",
               "peers_aspiration_college", "marstat_age17"]
BINARY = ["compcoll_age25", "intact", "hsprog", "tchgood", "schsafe"]
LABOR_SUFFIXES = ["unemployed", "out_of_labor_force", "employed",
                  "not_working_unclear", "active_military"]
WEEKS = ["weeks_" + s for s in LABOR_SUFFIXES]
PROPORTIONS = ["prop_" + s for s in LABOR_SUFFIXES]
DERIVED = ["total_weeks", "peers_college_ord", "married_age17"]
INTEGER = ["id", "age97", "father_educ_years", "mother_educ_years", "sibsz",
           "delinq", "res_children_age17"] + BINARY + WEEKS


def require(condition, message):
    """Stop on an unresolved issue rather than silently changing source values."""
    if not bool(condition):
        raise ValueError(message)


def clean_data(input_path, output_dir):
    input_path, output_dir = Path(input_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read as strings initially to preserve codes and detect unexpected entries.
    raw = pd.read_csv(input_path, dtype="string")
    raw.columns = raw.columns.str.strip()
    require(raw.columns.is_unique, "Duplicate column names require review.")
    require(set(raw.columns) == set(COLUMN_NAMES),
            "Unexpected schema. Review column names before cleaning this version.")
    before = raw.isna().sum()
    df = raw.rename(columns=COLUMN_NAMES).copy()

    # Strip whitespace and treat empty strings as missing.
    for column in df:
        df[column] = df[column].str.strip().replace("", pd.NA)

    # These are missing-response labels, not geographic categories.
    # 'Outside U.S.' (8 people) is also set to missing: a category that small gives
    # unstable estimates and can be absent from some cross-validation folds.
    recoded = {}
    outside_us = int(df["region_age17"].str.casefold().eq("outside u.s.").sum())
    for column in ["region_age17", "urban_rural_age17"]:
        mask = df[column].str.casefold().isin(
            ["non-interview", "invalid skip", "unknown", "outside u.s."])
        recoded[column] = int(mask.sum())
        df.loc[mask, column] = pd.NA

    # No undocumented mappings, e.g. guessed numeric missing codes, are applied.
    numeric = [c for c in df if c not in CATEGORICAL + ["dob"]]
    for column in numeric:
        df[column] = pd.to_numeric(df[column], errors="raise")
        values = df[column].dropna().astype(float)
        require(np.isfinite(values).all(), f"Nonfinite values in {column}.")
        require(values.ge(0).all(),
                f"Negative values in {column}; consult the codebook before recoding.")

    for column in INTEGER:
        values = df[column].dropna().astype(float)
        require(np.isclose(values, np.round(values)).all(),
                f"Unexpected noninteger values in {column}.")
        df[column] = df[column].astype("Int64")
    for column in BINARY:
        require(df[column].dropna().isin([0, 1]).all(),
                f"Unexpected binary code in {column}.")
    for column, upper in [("gpa", 4), ("grades8th", 4), ("asvab_mv_pct", 100)]:
        require(df[column].dropna().between(0, upper).all(),
                f"Out-of-range values in {column}; review source coding.")
    for column in PROPORTIONS:
        require(df[column].dropna().between(0, 1).all(),
                f"Out-of-range proportion in {column}.")

    df["dob"] = pd.to_datetime(df["dob"], format="%Y-%m-%d", errors="raise")
    require(df["id"].notna().all(), "Missing IDs require review.")
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()  # Only fully identical records are removed.
    require(not df["id"].duplicated().any(),
            "Conflicting records share an ID; do not discard them automatically.")

    # Verify provided employment proportions rather than replacing them.
    labor_columns = WEEKS + PROPORTIONS
    complete = df[labor_columns].notna().all(axis=1)
    partial = df[labor_columns].notna().any(axis=1) & ~complete
    require(not partial.any(), "Partial employment records require review.")
    total_weeks = df.loc[complete, WEEKS].astype(float).sum(axis=1)
    require(total_weeks.gt(0).all(), "Zero employment-history denominator.")
    require(np.allclose(df.loc[complete, PROPORTIONS].astype(float).sum(axis=1),
                        1, atol=1e-10, rtol=0),
            "Employment proportions do not sum to one.")
    for weeks, prop in zip(WEEKS, PROPORTIONS):
        require(np.allclose(df.loc[complete, weeks].astype(float) / total_weeks,
                            df.loc[complete, prop].astype(float), atol=1e-10, rtol=0),
                f"Inconsistent weeks and proportion: {prop}.")

    # Total weeks observed, so Q2 can filter or weight by length of history.
    df["total_weeks"] = df[WEEKS].astype(float).sum(axis=1).where(complete).astype("Int64")
    short_history = int(df["total_weeks"].lt(104).sum())

    # Keep the order of peer college aspirations as 0 (almost none) to 4 (almost all).
    peer_order = {"Almost none (<10%)": 0, "About 25%": 1, "About half (50%)": 2,
                  "About 75%": 3, "Almost all (>90%)": 4}
    peers = df["peers_aspiration_college"]
    require(peers.dropna().isin(list(peer_order)).all(),
            "Unexpected peers_aspiration_college label; update peer_order.")
    df["peers_college_ord"] = peers.map(peer_order).astype("Int64")

    # Marital status at 17 is 98% 'Never married'; collapse to married vs. not.
    marstat = df["marstat_age17"]
    require(marstat.dropna().isin(["Never married", "Married", "Separated", "Divorced"]).all(),
            "Unexpected marstat_age17 label; review before collapsing.")
    df["married_age17"] = (marstat == "Married").astype("Int64").where(marstat.notna())

    # Preserve missing predictors. Fit imputers/encoders inside training folds later.
    unemployment = df.loc[df["compcoll_age25"].notna()
                          & df["prop_unemployed"].notna()].copy()
    paths = [output_dir / "nlsy97_cleaned.csv",
             output_dir / "nlsy97_unemployment_sample.csv",
             output_dir / "cleaning_notes.md"]
    for frame, path in zip([df, unemployment], paths[:2]):
        require(path.resolve() != input_path.resolve(), "Cannot overwrite input.")
        frame.to_csv(path, index=False, na_rep="", date_format="%Y-%m-%d")

    lines = [
        "# NLSY97 cleaning notes", "",
        f"Input: {input_path.name}",
        f"Original: {len(raw):,} rows, {len(raw.columns)} columns.",
        f"Cleaned master: {len(df):,} rows, {len(df.columns)} columns.",
        f"Fully identical duplicate records removed: {duplicate_rows}.",
        f"Unemployment sample: {len(unemployment):,} rows; "
        f"{len(df) - len(unemployment):,} excluded for missing college/unemployment outcomes.",
        "", "## Cleaning decisions", "",
        "- Trimmed whitespace and converted blank strings to missing values.",
        "- Standardized column names using the explicit mapping below.",
        "- Converted Non-interview, Invalid Skip, and Unknown in location fields to missing.",
        "- Converted Outside U.S. (8 people) in location fields to missing; too rare to estimate reliably.",
        "- Added total_weeks (sum of all weeks_* columns; missing when no employment history).",
        "- Added peers_college_ord: peers_aspiration_college coded 0 = Almost none (<10%), 1 = About 25%, "
        "2 = About half (50%), 3 = About 75%, 4 = Almost all (>90%).",
        "- Added married_age17 (1 = Married at 17; 0 = Never married, Separated or Divorced). "
        "The original marstat_age17 is kept.",
        "- Parsed dates; checked unique IDs, binary codes, numeric bounds and integer counts.",
        "- Verified employment proportions sum to 1 and match each category's weeks divided by total recorded weeks.",
        "- Preserved all valid zeros, large values, and original text columns alongside the derived ones.",
        "- Did not impute, scale, encode categories, trim outliers, or fit any models.",
        "- Missing values are blank CSV cells; pandas.read_csv reads these as missing.",
        "", "Recoded location entries: " + ", ".join(f"{k}: {v:,}" for k, v in recoded.items()),
        "", "## Missing values", "",
        "| Cleaned column | Originally missing | Cleaned missing | Cleaned missing (%) |",
        "|---|---:|---:|---:|",
    ]
    for original, column in COLUMN_NAMES.items():
        missing = int(df[column].isna().sum())
        lines.append(f"| {column} | {int(before[original])} | {missing} | {100 * missing / len(df):.2f} |")
    for column in DERIVED:
        missing = int(df[column].isna().sum())
        lines.append(f"| {column} (derived) | n/a | {missing} | {100 * missing / len(df):.2f} |")
    lines += ["", "## Column mapping", "", "| Original | Cleaned |", "|---|---|"]
    lines += [f"| {a} | {b} |" for a, b in COLUMN_NAMES.items()]
    married = df["married_age17"]
    lines += [
        "", "## Derived columns", "",
        "These columns are added at the end of both output files. The original columns they come from are kept unchanged.",
        "",
        "| Column | Source | Definition | Why |",
        "|---|---|---|---|",
        "| total_weeks | weeks_* (all five) | Sum of weeks unemployed, out of the labor force, employed, "
        "not working (unclear) and in active military. Blank when the employment history is missing. | "
        "This is the denominator of every prop_* column. It ranges from "
        f"{int(df['total_weeks'].min())} to {int(df['total_weeks'].max())} weeks, and {short_history} people "
        "have under 104 weeks (2 years), so their proportions rest on little data. Q2 can filter or weight by it. |",
        "| peers_college_ord | peers_aspiration_college | 0 = Almost none (<10%), 1 = About 25%, "
        "2 = About half (50%), 3 = About 75%, 4 = Almost all (>90%). Blank when the source is blank. | "
        "The source is ordered text, and a CSV loses that order. The number keeps it, so the variable can enter "
        "a model as one ordered predictor instead of four dummies. |",
        "| married_age17 | marstat_age17 | 1 = Married; 0 = Never married, Separated or Divorced. "
        "Blank when the source is blank. | "
        f"{int(marstat.eq('Never married').sum()):,} people ({100 * marstat.eq('Never married').mean():.0f}%) of those with a recorded status were never married "
        f"and only {int(marstat.isin(['Separated', 'Divorced']).sum())} were separated or divorced, too few to estimate "
        f"separately. Married: {int(married.eq(1).sum())}. |",
        "",
        "Outside U.S. in region_age17 and urban_rural_age17 is now treated as missing. Only "
        f"{outside_us} people have it. A category that small gives unstable logistic-regression estimates and can be "
        "missing entirely from some cross-validation training folds. Those people stay in the data; only these two "
        "location values are blank.",
        "",
        "The script stops with an error if peers_aspiration_college or marstat_age17 contains a label "
        "the mappings above do not cover, so a changed source file cannot produce silent blanks.",
        "", "## Using the files", "",
        "Use the master for college-completion analysis, restricting to observed college outcomes if necessary. "
        "Use the unemployment sample for analyses requiring both outcomes. Predictors may still be missing.",
        "",
        "In models, use peers_college_ord and married_age17 rather than their text sources, and do not use both "
        "versions of the same variable together. total_weeks describes the outcome window: it is not a "
        "college-completion predictor.",
        "",
        "Fit numeric imputation, category encoding, and scaling (when needed) inside a scikit-learn Pipeline "
        "and cross-validation, using only each training fold. Do not fill the whole master with global means or medians.",
        "",
        "Exclude id, dob, total_weeks, and all employment week/proportion columns from the college-completion predictor set. "
        "age97 provides the existing age measure. Choose unemployment adjustment variables based on timing and confounding, "
        "not just predictive importance. Do not use other employment outcomes as adjustment variables.",
        "", "## Issues requiring documentation", "",
        f"Observed employment history ranges from {int(df['total_weeks'].min())} to "
        f"{int(df['total_weeks'].max())} weeks; {short_history} people have fewer than 104 weeks (2 years), "
        "so their proportions are noisy. Consider filtering or weighting by total_weeks in Q2.",
        "",
        "The supplied CSV does not establish which years or ages the employment histories cover. "
        "The checked unemployment proportion uses all five recorded labor-status categories in its denominator; "
        "it is not the conventional unemployed/(employed + unemployed) rate. Do not redefine it silently.",
        "",
        "The supplied materials do not fully document the derivation of sibsz, coarse grade scores, "
        "or the college-completion indicator. Numeric consistency checks cannot verify their source construction. "
        "Large income and family-size values are retained pending documentation rather than treated as errors.",
        "",
        "The script validates this course-file schema and stops on unexpected codes or inconsistencies in future files.",
    ]
    paths[2].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df, unemployment, paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("cleaned"))
    args = parser.parse_args()
    master, sample, outputs = clean_data(args.input_csv, args.output_dir)
    print(f"Cleaned master: {len(master):,} rows; unemployment sample: {len(sample):,} rows")
    for output in outputs:
        print(output.resolve())
