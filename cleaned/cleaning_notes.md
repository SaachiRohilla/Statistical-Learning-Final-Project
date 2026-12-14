# NLSY97 cleaning notes

Input: stat486_nlsy97_employment(1).csv
Original: 7,741 rows, 33 columns.
Cleaned master: 7,741 rows, 36 columns.
Fully identical duplicate records removed: 0.
Unemployment sample: 7,426 rows; 315 excluded for missing college/unemployment outcomes.

## Cleaning decisions

- Trimmed whitespace and converted blank strings to missing values.
- Standardized column names using the explicit mapping below.
- Converted Non-interview, Invalid Skip, and Unknown in location fields to missing.
- Converted Outside U.S. (8 people) in location fields to missing; too rare to estimate reliably.
- Added total_weeks (sum of all weeks_* columns; missing when no employment history).
- Added peers_college_ord: peers_aspiration_college coded 0 = Almost none (<10%), 1 = About 25%, 2 = About half (50%), 3 = About 75%, 4 = Almost all (>90%).
- Added married_age17 (1 = Married at 17; 0 = Never married, Separated or Divorced). The original marstat_age17 is kept.
- Parsed dates; checked unique IDs, binary codes, numeric bounds and integer counts.
- Verified employment proportions sum to 1 and match each category's weeks divided by total recorded weeks.
- Preserved all valid zeros, large values, and original text columns alongside the derived ones.
- Did not impute, scale, encode categories, trim outliers, or fit any models.
- Missing values are blank CSV cells; pandas.read_csv reads these as missing.

Recoded location entries: region_age17: 339, urban_rural_age17: 560

## Missing values

| Cleaned column | Originally missing | Cleaned missing | Cleaned missing (%) |
|---|---:|---:|---:|
| id | 0 | 0 | 0.00 |
| sex | 0 | 0 | 0.00 |
| dob | 0 | 0 | 0.00 |
| age97 | 0 | 0 | 0.00 |
| compcoll_age25 | 0 | 0 | 0.00 |
| race | 0 | 0 | 0.00 |
| father_educ_years | 1477 | 1477 | 19.08 |
| mother_educ_years | 539 | 539 | 6.96 |
| parinc | 557 | 557 | 7.20 |
| intact | 944 | 944 | 12.19 |
| sibsz | 865 | 865 | 11.17 |
| region_age17 | 0 | 339 | 4.38 |
| urban_rural_age17 | 0 | 560 | 7.23 |
| asvab_mv_pct | 1460 | 1460 | 18.86 |
| grades8th | 33 | 33 | 0.43 |
| hsprog | 51 | 51 | 0.66 |
| gpa | 43 | 43 | 0.56 |
| peers_aspiration_college | 91 | 91 | 1.18 |
| delinq | 11 | 11 | 0.14 |
| tchgood | 14 | 14 | 0.18 |
| schsafe | 16 | 16 | 0.21 |
| marstat_age17 | 59 | 59 | 0.76 |
| res_children_age17 | 1 | 1 | 0.01 |
| weeks_unemployed | 315 | 315 | 4.07 |
| weeks_out_of_labor_force | 315 | 315 | 4.07 |
| weeks_employed | 315 | 315 | 4.07 |
| weeks_not_working_unclear | 315 | 315 | 4.07 |
| weeks_active_military | 315 | 315 | 4.07 |
| prop_unemployed | 315 | 315 | 4.07 |
| prop_out_of_labor_force | 315 | 315 | 4.07 |
| prop_employed | 315 | 315 | 4.07 |
| prop_not_working_unclear | 315 | 315 | 4.07 |
| prop_active_military | 315 | 315 | 4.07 |
| total_weeks (derived) | n/a | 315 | 4.07 |
| peers_college_ord (derived) | n/a | 91 | 1.18 |
| married_age17 (derived) | n/a | 59 | 0.76 |

## Column mapping

| Original | Cleaned |
|---|---|
| ID | id |
| sex | sex |
| DOB | dob |
| age97 | age97 |
| compcoll_age25 | compcoll_age25 |
| race | race |
| father_educ_years | father_educ_years |
| mother_educ_years | mother_educ_years |
| parinc | parinc |
| intact | intact |
| sibsz | sibsz |
| region_age17 | region_age17 |
| urban_rural_age17 | urban_rural_age17 |
| asvab_mv_pct | asvab_mv_pct |
| grades8th | grades8th |
| hsprog | hsprog |
| gpa | gpa |
| peers_aspiration_college | peers_aspiration_college |
| delinq | delinq |
| tchgood | tchgood |
| schsafe | schsafe |
| marstat_age17 | marstat_age17 |
| res_children_age17 | res_children_age17 |
| weeks_Unemployed | weeks_unemployed |
| weeks_Out of labor force | weeks_out_of_labor_force |
| weeks_Employed | weeks_employed |
| weeks_Not working (unclear if unemployed or NILF) | weeks_not_working_unclear |
| weeks_Active military | weeks_active_military |
| prop_Unemployed | prop_unemployed |
| prop_Out of labor force | prop_out_of_labor_force |
| prop_Employed | prop_employed |
| prop_Not working (unclear if unemployed or NILF) | prop_not_working_unclear |
| prop_Active military | prop_active_military |

## Derived columns

These columns are added at the end of both output files. The original columns they come from are kept unchanged.

| Column | Source | Definition | Why |
|---|---|---|---|
| total_weeks | weeks_* (all five) | Sum of weeks unemployed, out of the labor force, employed, not working (unclear) and in active military. Blank when the employment history is missing. | This is the denominator of every prop_* column. It ranges from 1 to 1022 weeks, and 92 people have under 104 weeks (2 years), so their proportions rest on little data. Q2 can filter or weight by it. |
| peers_college_ord | peers_aspiration_college | 0 = Almost none (<10%), 1 = About 25%, 2 = About half (50%), 3 = About 75%, 4 = Almost all (>90%). Blank when the source is blank. | The source is ordered text, and a CSV loses that order. The number keeps it, so the variable can enter a model as one ordered predictor instead of four dummies. |
| married_age17 | marstat_age17 | 1 = Married; 0 = Never married, Separated or Divorced. Blank when the source is blank. | 7,578 people (99%) of those with a recorded status were never married and only 5 were separated or divorced, too few to estimate separately. Married: 99. |

Outside U.S. in region_age17 and urban_rural_age17 is now treated as missing. Only 8 people have it. A category that small gives unstable logistic-regression estimates and can be missing entirely from some cross-validation training folds. Those people stay in the data; only these two location values are blank.

The script stops with an error if peers_aspiration_college or marstat_age17 contains a label the mappings above do not cover, so a changed source file cannot produce silent blanks.

## Using the files

Use the master for college-completion analysis, restricting to observed college outcomes if necessary. Use the unemployment sample for analyses requiring both outcomes. Predictors may still be missing.

In models, use peers_college_ord and married_age17 rather than their text sources, and do not use both versions of the same variable together. total_weeks describes the outcome window: it is not a college-completion predictor.

Fit numeric imputation, category encoding, and scaling (when needed) inside a scikit-learn Pipeline and cross-validation, using only each training fold. Do not fill the whole master with global means or medians.

Exclude id, dob, total_weeks, and all employment week/proportion columns from the college-completion predictor set. age97 provides the existing age measure. Choose unemployment adjustment variables based on timing and confounding, not just predictive importance. Do not use other employment outcomes as adjustment variables.

## Issues requiring documentation

Observed employment history ranges from 1 to 1022 weeks; 92 people have fewer than 104 weeks (2 years), so their proportions are noisy. Consider filtering or weighting by total_weeks in Q2.

The supplied CSV does not establish which years or ages the employment histories cover. The checked unemployment proportion uses all five recorded labor-status categories in its denominator; it is not the conventional unemployed/(employed + unemployed) rate. Do not redefine it silently.

The supplied materials do not fully document the derivation of sibsz, coarse grade scores, or the college-completion indicator. Numeric consistency checks cannot verify their source construction. Large income and family-size values are retained pending documentation rather than treated as errors.

The script validates this course-file schema and stops on unexpected codes or inconsistencies in future files.
