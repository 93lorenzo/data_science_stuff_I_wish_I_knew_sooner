# Data Science stuff I wish I knew sooner: Rare Labels and Target Encoding

A high-cardinality category can carry useful signal, but its values rarely occur equally
often. A few categories may be common while many appear only a handful of times.
Target encoding gives each category a compact, outcome-informed value, but an average
estimated from only a few examples is unstable. And because that average uses the outcome,
computing it before a validation split can leak the answer into the feature.

Rare-label grouping pools infrequent categories before target encoding. The tricky part is
deciding what counts as rare: group too little and estimates stay noisy; group too much and
useful distinctions disappear. The `tol` threshold is therefore a parameter to tune, not a
universal constant.

The companion notebook works through those decisions on NYC taxi pickup zones. It measures
how several thresholds change the number of zones and trips grouped, then selects `tol`
with cross-validation inside the full pipeline and evaluates the chosen pipeline on a
held-out test set. It also demonstrates target-encoding leakage with a random category that
has no relationship to the outcome.

## Dataset

The examples use January 2024 [NYC Yellow Taxi Trip Records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
They keep valid credit-card trips, for which tip amounts are recorded, and predict
`well_tipped` (whether a tip is at least 20% of the fare). `PULocationID` is a nominal
pickup-zone category; its numeric value is an identifier, not a measurement.

## Rare-label grouping

`RareLabelEncoder` groups categories below a frequency threshold into one `Other` bucket.
For example:

```python
RareLabelEncoder(tol=0.001, n_categories=1, replace_with="Other")
```

With 150,000 rows, `tol=0.001` corresponds to roughly 150 examples per category. The
notebook compares several thresholds and reports both how many distinct zones are merged
and what share of trips those zones represent. These figures describe the raw feature; the
evaluated model refits the encoder on each training fold.

On the notebook's training split, `tol=0.0001` pools 108 zones and 548 trips (0.5%) into
`Other`, leaving 115 groups. At `tol=0.005`, 180 zones and 6,960 trips (5.8%) are pooled,
leaving 43 groups. That is a substantial change in representation from changing one
threshold.

## Target encoding, leakage, and tuning

`TargetEncoder` maps each category to a smoothed estimate of its target rate. If it is fit
on the full dataset before validation, validation labels influence their own features. The
notebook shows this with a random high-cardinality ID, then avoids the leak by placing both
encoders inside the cross-validated pipeline.

The threshold is chosen using `GridSearchCV`, with `RareLabelEncoder` and `TargetEncoder`
refit in each fold. The final score is measured on a separate holdout set that was not used
to choose the threshold:

```python
pipeline = Pipeline([
    ("rare_label", RareLabelEncoder(n_categories=1, replace_with="Other")),
    ("target_encoder", TargetEncoder(target_type="binary")),
    ("model", LogisticRegression(max_iter=300)),
])
search = GridSearchCV(
    pipeline,
    {"rare_label__tol": [0.0001, 0.0005, 0.001, 0.0025, 0.005]},
    cv=cv,
    scoring="roc_auc",
)
search.fit(X_train, y_train)
```

For this fixed sample, the best candidate was `tol=0.001`, though its mean CV AUC (0.5562)
was only slightly above the other candidates. On the untouched test set, the tuned pipeline
scored 0.5539 AUC versus 0.5200 for treating the zone ID as a raw number. The small
difference between thresholds is a useful reminder: tune the parameter, but don't expect
every dataset to produce a dramatic gain.

Gridsearch is the simplest way to find params, in a future article I will introduce different ways such as the random search and the Bayesian search using optuna.

## Running the notebook

```bash
cd 7-encoding-pipelines-and-leakage
uv sync
uv run jupyter notebook
```

Or open `7-Encoding-Pipelines-and-Leakage.ipynb` in VS Code and select the `.venv`
kernel.

## References

- [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- [scikit-learn — `TargetEncoder`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html)
- [feature-engine — `RareLabelEncoder`](https://feature-engine.trainindata.com/en/latest/api_doc/encoding/RareLabelEncoder.html)
- [scikit-learn — `Pipeline` and composite estimators](https://scikit-learn.org/stable/modules/compose.html)
- [scikit-learn — `GridSearchCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
