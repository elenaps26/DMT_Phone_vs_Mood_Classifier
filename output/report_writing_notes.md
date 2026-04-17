# Report Writing Notes

## Task 1A: Dataset Description / EDA

- Raw dataset size: `376,912` timestamped rows.
- Number of users: `27`.
- Number of variables: `19`.
- Date range: `2014-02-17` to `2014-06-09`.
- Variables include mood/affect (`mood`, `circumplex.arousal`, `circumplex.valence`), behavior (`activity`, `screen`, `call`, `sms`), and app-category durations (`appCat.*`).
- The data are event-based and highly irregular in time, so one user-day may contain many app records but only a few self-report measurements.
- Mood is the central target variable and is observed on `5,628` raw rows.
- Raw mood distribution:
  - mean `6.99`
  - std `1.03`
  - median `7.00`
  - skewness `-0.83`
- Circumplex valence is strongly positively related to mood even before engineering:
  - same-day Spearman `r ≈ 0.631`
- Activity and screen are much noisier and more weakly associated with mood:
  - same-day activity vs mood `r ≈ 0.115`
  - same-day screen vs next-day mood `r ≈ 0.117`
- Daily pivot size before later classification filtering: `1,973` user-days.
- Per-user observation windows vary:
  - e.g. `AS14.01` has `72` active days across a `78`-day span
  - several users have non-trivial missing-day gaps

## Figure Takeaways

### Fig. 1: Mood Distributions

- Mood is concentrated around the upper-middle of the scale rather than being uniformly spread.
- Mean raw mood is close to `7`, indicating the sample is not centered around neutral/low mood.
- Distribution is slightly left-skewed, so very low mood values are relatively uncommon.
- Per-user daily mood boxplots show meaningful heterogeneity between users, which supports considering personalized or user-relative features.

### Fig. 2: Observation Counts per Variable

- Observation density is highly imbalanced across variables.
- `screen` and app-category variables dominate the raw dataset.
- `sms` is especially sparse.
- This imbalance justifies aggregation to the daily level and careful treatment of missingness, because not all variables are measured with the same frequency.

### Fig. 3: Mood Time Series for Representative Users

- Users differ meaningfully in average mood level and temporal stability.
- There are clear gaps in some users’ observation windows.
- This supports two arguments:
  - temporal history features are likely useful
  - gap handling matters because “last observed mood” is not always “yesterday’s mood”

### Fig. 4: Missingness Heatmap

- Coverage differs strongly across users and variables.
- At the daily level, missingness is structural rather than random for many variables.
- Daily coverage before zero-fill/imputation:
  - mood available on `1,268 / 1,973` user-days
  - activity available on `1,188 / 1,973`
  - screen available on `1,207 / 1,973`
  - many app categories are much sparser
- This supports distinguishing between:
  - structural zeroes (`call`, `sms`)
  - true missingness (`activity`, `screen`, many app categories) -> only when non-active/measurement day

### Fig. 5: Temporal Patterns

- Weekend effect exists but is modest:
  - weekday mean mood `6.941`
  - weekend mean mood `7.113`
  - t-test `t = -3.789`, `p = 0.000158`
- Mood by weekday:
  - Monday `6.924`
  - Tuesday `6.909`
  - Wednesday `6.906`
  - Thursday `6.953`
  - Friday `7.007`
  - Saturday `7.199`
  - Sunday `7.027`
- Mood is positively autocorrelated:
  - mean per-user lag-1 autocorrelation `0.238`
  - one-sample t-test `t = 7.094`, `p = 1.56e-07`
- This strongly supports including lagged mood/history features in the non-temporal model.

### Fig. 6: Correlation Matrix of Daily Variables

- Mood is most strongly related to valence and mood-history variables.
- Many raw app variables are correlated with each other, which argues against keeping every app category in the final model.
- App usage features are more useful as aggregates (e.g. diversity, entertainment total) than as a full unfiltered block.

### Fig. 7: Scatter Plots with Mood

- Valence has the clearest monotonic relationship with daily mood.
- Activity is positive but weaker and noisier.
- Screen is only weakly associated with mood and is probably more useful when combined with temporal or user-relative context.

### Fig. 8: Feature Correlation / Engineered Features

- Important methodological point for the report:
  - Fig. 8 shows correlations with same-day mood, which is useful for feature intuition
  - but classification is based on next-day mood, so final feature choice should be based on next-day validation performance, not same-day `r` alone
- Strong next-day training correlations (true next-day target, train period only):
  - `mood`: `r ≈ 0.494`
  - `mood_roll5_mean`: `r ≈ 0.447`
  - `mood_lag1`: `r ≈ 0.384`
  - `mood_lag2`: `r ≈ 0.294`
  - `circumplex.valence`: `r ≈ 0.263`
  - `circumplex.valence_roll5_mean`: `r ≈ 0.221`
- Medium-strength but still potentially useful next-day features:
  - `entertainment_total`: `r ≈ 0.172`
  - `app_diversity`: `r ≈ 0.163`
  - `screen`: `r ≈ 0.117`
  - `activity`: `r ≈ 0.115`

## Task 1B: Cleaning / Missing Data / Imputation

- Cleaning sequence used:
  - remove rows with missing `value`
  - remove out-of-range values using variable-specific semantic bounds
  - remove exact duplicates
  - average conflicting duplicate values with same `(id, time, variable)` key
- Cleaning counts:
  - raw missing `value` rows removed: `202`
  - out-of-range violations removed: `4`
  - exact duplicates removed: `6`
  - conflicting duplicate rows: `70` rows across `35` duplicate keys
  - rows after cleaning and duplicate resolution: `376,665`
- Variable-specific bounds were preferred to generic outlier rules because many variables are bounded by design:
  - mood `1–10`
  - arousal and valence `-2–2`
  - activity `0–1`
  - `call` and `sms` should equal `1` at the event level
- Daily zero-fill strategy:
  - `call` and `sms` were filled with zero because missingness there reasonably means “no event”
  - `screen` and app-category values were zero-filled only under the notebook’s “active-day” logic
- Important caveat to mention:
  - `100` mood days had missing raw screen time but were later zero-filled to `0`
  - this was identified as a possible measurement artifact rather than true no-phone-use
- Imputation focused on the advanced time-series setting and compared temporal methods rather than generic cross-sectional imputation.
- Mood rows available before imputation: `1,268`.
- Missing values across interpolated variables before interpolation: `120`.
- After interpolation, `activity` still had `94` missing values, meaning long gaps were intentionally not fully filled.
- This is defensible because long missing stretches are not well approximated by local interpolation.

## Task 1B: Alternatives Considered but Not Kept

- IQR-based outlier removal was considered but not adopted.
- Winsorization was considered but not adopted.
- Reason:
  - many variables are not approximately symmetric
  - durations are legitimately heavy-tailed
  - variable-specific semantic bounds are more defensible than generic tail trimming
  - Extreme data points within valid range might be valuable for training
- A more aggressive “app time handling” rule was explored because some app-category durations exceed screen time.
- App-time anomaly findings:
  - `131 / 1,307` non-null screen days had at least one app category greater than screen time
  - for classifier-relevant app features, the issue was smaller:
    - `entertainment_total > screen` on `15` days
    - `appCat.office > screen` on `3` days
    - relevant app-over-screen anomaly on `82` days
- Raw rule `app_time > time since previous measurement` was rejected because it is far too aggressive:
  - `137,453 / 233,405` raw app rows (`58.89%`) exceed the time since the previous timestamp
- Robustness checks for app-time handling:
  - current best non-personalized set: test weighted F1 `0.524`
  - clip relevant app times to screen: `0.519`
  - set suspicious values to NaN when `screen < 600`: `0.525`
  - set all app>screen values to NaN: `0.525`
- Conclusion:
  - aggressive app-time correction did not improve classification
  - best decision is to keep the original values and present the cleaning alternatives as robustness checks rather than default preprocessing

## Task 1C: Feature Engineering

- Daily aggregation logic:
  - `mood`, `circumplex.arousal`, `circumplex.valence`, `activity`: daily mean
  - `screen` and `appCat.*`: daily sum
  - `call`, `sms`: daily event count
- Engineered features originally added:
  - `weekday_num`
  - `is_weekend`
  - `mood_within_day_std`
  - `app_diversity`
  - `phone_free_day`
  - temporal history features such as `mood_lag1`, `mood_lag2`, `mood_roll5_mean`, `mood_roll5_std`
  - analogous valence and activity history features
  - `entertainment_total = appCat.entertainment + appCat.game`
- Feature engineering was guided by two goals:
  - represent temporal history for non-temporal classifiers
  - compress sparse / correlated app signals into more stable aggregates
- Same-day associations used as motivation for feature engineering:
  - `circumplex.valence` vs mood: `r ≈ 0.631`
  - `mood_lag1` vs mood: `r ≈ 0.478`
  - `mood_roll5_mean` vs mood: `r ≈ 0.464`
  - `mood_within_day_std` vs mood: `r ≈ -0.225`
  - `app_diversity` vs mood: `r ≈ 0.130`
  - `entertainment_total` vs mood: `r ≈ 0.120`

## Feature Selection / Final Dataset Preparation

- Important report argument:
  - reducing features is not automatically better than keeping everything
  - but keeping everything is also not optimal
  - the best-performing setup came from targeted curation plus validation-based selection
- Clean final classification dataset:
  - file: `data/6final_classification_dataset.csv`
  - rows: `1,216`
  - train/test split: `990 / 226`
  - train class counts:
    - low `388`
    - high `322`
    - medium `280`
  - test class counts:
    - low `80`
    - medium `76`
    - high `70`
- Feature-set comparisons with the stricter next-day setup:
  - full `30` features: test weighted F1 `0.495`
  - base curated `19` features: `0.522`
  - best non-personalized `21` features: `0.524`
  - exploratory personalized `20` features: `0.529` when retrained on the full train split after validation-based selection
- Strong report message:
  - “feature reduction” alone is not the objective
  - the objective is selecting a stable, interpretable subset that improves validation/test performance over the naïve full set

## Non-Personalized Feature Selection Story

- Base curated feature set:
  - `mood`
  - `mood_lag1`
  - `mood_lag2`
  - `mood_roll5_mean`
  - `mood_roll5_std`
  - `circumplex.valence`
  - `circumplex.valence_lag1`
  - `circumplex.valence_roll5_mean`
  - `activity`
  - `activity_lag1`
  - `activity_roll5_mean`
  - `screen`
  - `app_diversity`
  - `entertainment_total`
  - `appCat.office`
  - `is_weekend`
  - `valence_delta1`
  - `activity_delta1`
  - `high_activity_day`
- Forward-selection result before personalized mood-baseline experiment:
  - base set: validation `0.578`, test `0.491`
  - `+ valence_dev_from_user_mean`: validation `0.586`, test `0.514`
  - `+ screen_delta1`: validation `0.590`, test `0.524`
- This is the strongest non-personalized final story because it improves materially over the full feature set while staying interpretable.

## Personalized Features: Experiment and Interpretation

- Added personalized mood-baseline features:
  - `mood_user_mean_past`
  - `mood_user_std_past`
  - `mood_dev_from_user_mean`
  - `mood_z_from_user_mean`
- Training correlations suggested these might help:
  - `mood_user_mean_past`: `r ≈ 0.428`
  - `mood_user_std_past`: `r ≈ -0.261`
  - `mood_z_from_user_mean`: `r ≈ 0.191`
  - `mood_dev_from_user_mean`: `r ≈ 0.183`
- Validation-based forward selection result:
  - base `19` features: validation `0.578`, test `0.491`
  - `+ mood_user_mean_past`: validation dropped to `0.541`
  - `+ mood_user_std_past`: validation improved to `0.607`
  - no further personalized additions improved validation after that
- Interpretation:
  - personalized baseline features were plausible but not uniformly useful
  - `mood_user_mean_past` appears redundant with current mood and mood-history features
  - `mood_user_std_past` may capture user volatility rather than level, which can help the model differentiate stable vs unstable users
- Caution for writing:
  - the exploratory personalized set is promising, but it should be presented as a comparison experiment rather than the only uncontested final answer
  - if the report prefers the safer narrative, emphasize the non-personalized `21`-feature set (`0.524`) as the main result and the personalized set as an exploratory extension

## Task 2A: Classification Setup

- Core prediction task:
  - classify next-day mood into three classes (`low`, `medium`, `high`)
- Important methodological improvement over the original notebook:
  - keep only true next-day rows (`gap_to_target == 1`)
  - split by target date rather than current-row date
  - avoid mixing non-consecutive targets into a “next-day” task
- Original notebook RF setup achieved weighted F1 around `0.513`, but that setup mixed in some target/split leakage issues.
- After tightening the setup, the full feature list dropped to `0.495`, showing that cleaner evaluation is stricter but more credible.
- The final non-temporal classifier is a Random Forest with median imputation for missing values.
- Strong comparison line for the report:
  - flawed but optimistic setup: `0.513`
  - strict full-feature setup: `0.495`
  - curated base feature set: `0.522`
  - curated best non-personalized set: `0.524`

## Classification Alternatives Considered but Not Kept

- Hard feature filtering by `|r| > 0.2` was considered but rejected.
- Reason:
  - several medium-strength features improve performance in combination even if their individual correlation is modest
- Keeping all engineered features was tested and performed worse than curated subsets.
- Extremely reduced feature sets were also not clearly superior:
  - small reduction alone did not consistently beat the best curated subsets
- Personalized mood features were added for comparison, but most did not produce a stable gain.
- Additional missingness indicators (`screen_missing`, `valence_missing`) did not add value in forward selection.
- App-time anomaly handling did not improve classification and therefore was kept out of the final preprocessing pipeline.

## LSTM / Temporal Model Status

- A separate temporal model path exists in the notebook, but it should be reported cautiously in its current state.
- The conceptual rationale is strong:
  - LSTM should use raw daily sequences rather than the RF-style lag/rolling feature list
- However, the current notebook version uses the test set in the early-stopping/validation loop, so it should be revised before being treated as the final benchmark.
- If the report mentions the LSTM at this stage, frame it as:
  - a temporal benchmark under development
  - useful for methodological comparison
  - not yet as final/cleanly validated as the RF pipeline

## Strong Narrative Arc for the Report

- Start from the fact that the dataset is irregular, sparse, and behaviorally heterogeneous across users.
- Show that cleaning was based on variable semantics, not generic thresholding.
- Explain that time-series-aware imputation and daily aggregation were necessary to produce usable user-day records.
- Argue that the strongest predictive signal comes from mood history and valence history, not from blindly keeping all app categories.
- Show that a stricter next-day prediction setup initially reduced score, but improved the credibility of the result.
- Emphasize that targeted feature engineering and validation-based feature selection recovered and improved performance.
- Present the app-time cleaning ideas and alternative feature-selection strategies as thoughtful robustness checks that were tested and rejected when they did not add value.

## Files Worth Citing While Writing

- `output/table1_descriptive_stats.csv`
- `output/table2a_daily_base.csv`
- `output/table2b_daily_derived.csv`
- `output/user_info.csv`
- `output/feature_selection_forward_results.csv`
- `data/6final_classification_dataset.csv`
- `data/7final_classification_best_features.csv`
