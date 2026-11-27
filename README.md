
The joblib files in `Models/` are the saved models (AdaBoost, Random Forest, XGBoost, LinearBoost), one per stage. Model scores and comparisons are in the report.

Shared model code lives in `src/` (see [Layout](#layout)).

Link to Report: https://docs.google.com/document/d/1OSLztC1X4JzbGTAP5s8H_3Ub6iCMYvPV1CBF74pECO0/edit?usp=sharing

## Quick start

```bash
pip install -r requirements.txt
python -m eval.run_bench                # writes results/ (needed by /students and /metrics)
uvicorn api.main:app --reload           # API + docs at http://127.0.0.1:8000/docs
```

In a second terminal, serve the frontend:

```bash
cd frontend
python -m http.server 5173              # http://127.0.0.1:5173
```

Uvicorn only serves the API. The frontend is a static file and needs its own server (or a `StaticFiles` mount, see [Frontend](#frontend)). Do not open `index.html` straight from disk: browsers send no usable origin and the API's CORS rules will block it.

## Models

### XGBoost (from scratch)

`xgboost_scratch_mod.py` implements XGBoost from scratch, with binary logistic loss and histogram-based split finding. It trains one model per processed dataset, using the same train/test split (`test_size=0.2, random_state=67`, stratified), 5-fold CV (`seed=420`) and F1-on-Dropout metric as the AdaBoost and Random Forest notebooks, so the scores are directly comparable.

- Train (~15 min): `python xgboost_scratch_mod.py`. The models are saved to `Models/XGBoost_Models/`.
- Load a saved model (the classes must be imported first):
  ```python
  import joblib
  from xgboost_scratch_mod import MyXGBoostClassifier, XGBRegressionTree, XGBTreeNode
  model = joblib.load("Models/XGBoost_Models/xgboost_3rdsem.joblib")
  ```

### LinearBoost (from scratch)

`src/linearboost.py` implements LinearBoost (Keshavarz & Rawassizadeh, 2024): AdaBoost-SAMME with the **SEFR** linear classifier as its weak learner. Both SEFR and the boosting loop are written by hand. sklearn supplies only helpers: the estimator base classes, input validation, `OneHotEncoder` for the categorical codes, and `MinMaxScaler`/`QuantileTransformer` to map numeric features into [0, 1], as SEFR needs non-negative inputs.

- SEFR, weighted: wⱼ = (μ⁺ⱼ − μ⁻ⱼ)/(μ⁺ⱼ + μ⁻ⱼ) from the sample-weighted class means, and the bias b = (W⁻·mean(s⁺) + W⁺·mean(s⁻))/(W⁺ + W⁻).
- Boosting: α = lr·log((1−err)/err), with mistakes up-weighted by e^α. It stops early once a learner's weighted error reaches 0.5. P(class) = sigmoid(2·Σαₘhₘ(x)).
- `feature_contributions(X)` gives each original feature's α-weighted linear evidence, Σₘ αₘ·wₘⱼ·x̃ⱼ.
- Train it (under a minute) with `python train_linearboost.py`. It uses the same split, CV and F1-on-Dropout metric as the other models. The grid is n_estimators {25, 50, 100, 200, 500} × lr {0.02, 0.05, 0.1, 0.5, 1.0} × scaler {minmax, quantile}.

### Evaluation

`python -m eval.run_bench` (add `--no-cv` to skip CV) scores every saved model on the shared test split (726 students per stage). It writes `results/metrics.json`, `results/test_predictions.csv` and `results/comparison.md`. CV is 5-fold on the training split (seed 420), re-fitting each saved config.

"Ensemble (mean)" is an equal-weight average of the four models' P(dropout). It is a placeholder for a tuned soft-voting ensemble: drop an `ensemble_{1st,2nd,3rd}sem.joblib` into `Models/Ensemble_Models/` and `predict()` uses it instead. The frontend does not offer the ensemble; it is only available through the API.

> The saved AdaBoost models were refit **without** `categorical_features`, so the CV scores `run_bench` reports for them are lower than the notebook's, which used categorical trees.

## API (FastAPI)

```bash
uvicorn api.main:app --reload          # http://127.0.0.1:8000/docs
```

CORS allows the Vite dev server and `http://localhost:5173` / `http://127.0.0.1:5173` by default, which also covers the static frontend above. Set `ALLOWED_ORIGINS` to a comma-separated list to add another origin, e.g. `ALLOWED_ORIGINS="http://localhost:5173,https://app.example.com"`. The models and results are loaded once at startup. Run `python -m eval.run_bench` first so `/students` and `/metrics` have data; otherwise they return 503.

`stage` is 1 (at enrolment), 2 (after the 1st semester) or 3 (after the 2nd semester). `model` is `adaboost | rf | xgboost | linearboost | ensemble`. Feature names are the CSV column names with surrounding whitespace stripped, so `"Daytime/evening attendance"` has no trailing tab.

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | | `{status, models_loaded, results_loaded}` |
| `GET /schema/{stage}` | | `{stage, name, models, features: [{name, type: categorical\|binary\|numeric, default, options: [{value, label}] \| min, max, integer}]}` |
| `POST /predict` | `{stage, model, features: {name: value}}` | `{stage, model, p_dropout, label, contributions: [{feature, value}], others: {model: p_dropout}}` |
| `POST /predict_batch` | `{stage, model, rows: [{name: value \| null}]}` (max 5000 rows) | `{stage, model, results: [{row, p_dropout, label, error}]}` |
| `POST /whatif` | same as `/predict` | `{stage, model, p_before, changes: [{change, p_before, p_after, flips}]}` (top 3 that lower risk) |
| `GET /students` | `?stage=&model=&filter=all\|misclassified\|disagree&sort=risk\|row&limit=&offset=` | `{total, items: [{row, y_true, p_dropout, label, correct, p_by_model}]}` (test set) |
| `GET /students/{row}` | `?stage=` | `{row, stage, in_test_set, y_true, features, p_by_model}` (`features` can be POSTed straight to `/predict`) |
| `GET /metrics` | | contents of `results/metrics.json` |

- **Validation:** `features` must contain exactly the stage's features. Categorical and binary values must be codes seen in the data, and numeric values must lie within 10% of the observed range (whole numbers where the data is integer). Anything else returns 422 with a message naming each bad field.
- **Batch scoring:** `/predict_batch` validates each row the same way but does not reject the request. A row that is invalid (including blank or non-numeric cells, sent as `null`) comes back with `p_dropout: null` and an `error` message, and the other rows are still scored. It returns no contributions, to keep large uploads fast.
- **Probabilities:** each model's own `predict_proba` gives P(dropout); the label is Dropout when it is 0.5 or higher. The scores are not calibrated and the threshold is not tuned.
- **Contributions:** a positive value pushes toward Dropout, sorted by |value|. AdaBoost gives α-weighted tree votes, and LinearBoost its linear evidence. RF, XGBoost and the ensemble give the change in P(dropout) when that feature is reset to the training median or mode. Because that reference is also the form's default student, a student with typical values gets all-zero contributions for those models.
- **What-if:** `/whatif` tries one change at a time (tuition up to date, scholarship, clearing debt, passing 1 or 2 more units per semester) and returns the top 3 that lower risk. These are model associations, not causal effects.
- Code-to-label maps for the dropdowns are in `src/labels.json`, taken from the UCI dataset page.

Run the tests with `pytest tests/`.

## Frontend

`frontend/index.html` is a single file with no build step. It talks to the API at the address in its sidebar (default `http://127.0.0.1:8000`).

- **Model and semester:** choose the model family (AdaBoost, Random Forest, XGBoost, LinearBoost) and the student's semester. The sidebar shows the file this maps to, e.g. `Models/XGBoost_Models/xgboost_2ndsem.joblib`.
- **Upload CSV:** comma- or semicolon-separated, with the dataset's column headings (trailing whitespace in headings is ignored). Only the columns needed for the chosen semester are required, and extra columns are ignored. Results can be sorted, filtered to flagged students, and downloaded as a CSV with `p_dropout`, `predicted_label` and `error` columns appended.
- **Enter manually:** the form is built from `/schema/{stage}`, with labelled dropdowns for categorical fields, and shows the prediction, what drives it, the other models' scores and the suggested changes from `/whatif`.
- **Try your own what-if:** after a manual prediction, change tuition status, scholarship, debt, or approved units and grades per semester to see the new risk next to the original. It scores through `/predict_batch`.

To serve the page from the API instead of a second server, add this at the very end of `api/main.py` (after all endpoints) and open `http://127.0.0.1:8000`:

```python
from fastapi.staticfiles import StaticFiles
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
```

## Layout

```
src/models.py        TreeNode, MyDecisionTree, MyRandomForest (moved out of the notebooks)
src/linearboost.py   SEFR + MyLinearBoostClassifier (from scratch)
src/loading.py       paths, stages, fixed split, joblib loader (+ __main__ unpickling shim)
src/predict.py       predict(stage, model, features) used by the API, bench and what-if
src/whatif.py        one-change-at-a-time what-if engine
src/labels.json      integer code -> label maps (UCI dataset docs)
eval/run_bench.py    scores every model, writes results/
api/                 FastAPI app + Pydantic schemas
frontend/index.html  single-file web UI (CSV upload, manual entry, what-if)
docs/architecture.md system-architecture paragraph for the report
train_linearboost.py tunes/trains LinearBoost
xgboost_scratch_mod.py tunes/trains XGBoost
```

## Environment

Tested with Python 3.15 and the versions pinned in `requirements.txt` (scikit-learn 1.9.1). The AdaBoost joblibs were saved with scikit-learn 1.8.0, and they load and predict identically on 1.9.1 (the bench reproduces the notebook scores exactly), so the loader silences sklearn's version warning. The Docker image should pin these same versions.
