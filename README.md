Project notebook is messy rn, will split into proper py files

data.csv is the raw downloaded data

for_n_sem.csv is the data after dropping some columns

the joblib files in `Models/` are the saved models (AdaBoost, Random Forest, XGBoost, LinearBoost), one per stage

Shared model code now lives in `src/` (see [Layout](#layout)).

Link to Report: https://docs.google.com/document/d/1OSLztC1X4JzbGTAP5s8H_3Ub6iCMYvPV1CBF74pECO0/edit?usp=sharing

## XGBoost (from scratch)

`xgboost_scratch_mod.py` implements XGBoost from scratch, with binary logistic loss and histogram-based split finding. It trains one model per processed dataset, using the same train/test split (`test_size=0.2, random_state=67`, stratified), 5-fold CV (`seed=420`) and F1-on-Dropout metric as the AdaBoost and Random Forest notebooks. The scores are therefore directly comparable.

- Train (~15 min): `python xgboost_scratch_mod.py`. The models are saved to `Models/XGBoost_Models/`.
- Load a saved model (the classes must be imported first):
  ```python
  import joblib
  from xgboost_scratch_mod import MyXGBoostClassifier, XGBRegressionTree, XGBTreeNode
  model = joblib.load("Models/XGBoost_Models/xgboost_3rdsem.joblib")
  ```

| Model | Best config | CV F1 | Test F1 (Dropout) | Test Accuracy |
|---|---|---|---|---|
| 3rd sem onwards | 200 trees, depth 3, lr 0.1, λ=5 | 0.880 | 0.888 | 0.916 |
| 2nd sem | 100 trees, depth 2, lr 0.3, λ=1 | 0.854 | 0.850 | 0.888 |
| 1st sem | 200 trees, depth 3, lr 0.1, λ=1 | 0.703 | 0.717 | 0.791 |

## LinearBoost (from scratch)

`src/linearboost.py` implements LinearBoost (Keshavarz & Rawassizadeh, 2024): AdaBoost-SAMME with the **SEFR** linear classifier as its weak learner. Both SEFR and the boosting loop are written by hand. sklearn supplies only helpers: the estimator base classes, input validation, `OneHotEncoder` for the categorical codes, and `MinMaxScaler`/`QuantileTransformer` to map numeric features into [0, 1], as SEFR needs non-negative inputs.

- SEFR, weighted: wⱼ = (μ⁺ⱼ − μ⁻ⱼ)/(μ⁺ⱼ + μ⁻ⱼ) from the sample-weighted class means, and the bias b = (W⁻·mean(s⁺) + W⁺·mean(s⁻))/(W⁺ + W⁻).
- Boosting: α = lr·log((1−err)/err), with mistakes up-weighted by e^α. It stops early once a learner's weighted error reaches 0.5. P(class) = sigmoid(2·Σαₘhₘ(x)).
- `feature_contributions(X)` gives each original feature's α-weighted linear evidence, Σₘ αₘ·wₘⱼ·x̃ⱼ.
- Train it (under a minute) with `python train_linearboost.py`. It uses the same split, CV and F1-on-Dropout metric as the other models. The grid is n_estimators {25, 50, 100, 200, 500} × lr {0.02, 0.05, 0.1, 0.5, 1.0} × scaler {minmax, quantile}.

| Model | Best config | CV F1 | Test F1 (Dropout) | Test Accuracy |
|---|---|---|---|---|
| 3rd sem onwards | 200 rounds (177 used), lr 0.1, quantile | 0.847 | 0.838 | 0.872 |
| 2nd sem | 500 rounds (283 used), lr 0.05, quantile | 0.817 | 0.816 | 0.857 |
| 1st sem | 50 rounds, lr 0.05, quantile | 0.714 | 0.717 | 0.781 |

## Model comparison

`python -m eval.run_bench` (add `--no-cv` to skip CV) scores every saved model on the shared test split (726 students per stage). It writes `results/metrics.json`, `results/test_predictions.csv` and `results/comparison.md`. CV is 5-fold on the training split (seed 420), re-fitting each saved config. "Ensemble (mean)" is an equal-weight average of the four models' P(dropout). It is a placeholder for the tuned soft-voting ensemble: drop an `ensemble_{1st,2nd,3rd}sem.joblib` into `Models/Ensemble_Models/` and `predict()` uses it instead.

### Stage 1: At enrolment

| Model | CV F1 (mean ± std) | Test F1 (Dropout) | Precision | Recall | Accuracy | ROC AUC |
|---|---|---|---|---|---|---|
| AdaBoost | 0.690 ± 0.029 | 0.698 | 0.752 | 0.651 | 0.780 | 0.861 |
| Random Forest | 0.676 ± 0.013 | 0.657 | 0.795 | 0.560 | 0.771 | 0.864 |
| XGBoost | 0.703 ± 0.021 | **0.717** | 0.760 | 0.680 | 0.791 | 0.873 |
| LinearBoost | 0.714 ± 0.019 | 0.717 | 0.726 | 0.708 | 0.781 | 0.827 |
| Ensemble (mean) | — | 0.711 | 0.745 | 0.680 | 0.784 | 0.874 |

### Stage 2: After 1st semester

| Model | CV F1 (mean ± std) | Test F1 (Dropout) | Precision | Recall | Accuracy | ROC AUC |
|---|---|---|---|---|---|---|
| AdaBoost | 0.839 ± 0.008 | **0.860** | 0.891 | 0.831 | 0.894 | 0.936 |
| Random Forest | 0.834 ± 0.016 | 0.839 | 0.909 | 0.778 | 0.883 | 0.942 |
| XGBoost | 0.854 ± 0.011 | 0.850 | 0.895 | 0.810 | 0.888 | 0.947 |
| LinearBoost | 0.817 ± 0.006 | 0.816 | 0.819 | 0.813 | 0.857 | 0.896 |
| Ensemble (mean) | — | 0.842 | 0.872 | 0.813 | 0.880 | 0.942 |

### Stage 3: After 2nd semester

| Model | CV F1 (mean ± std) | Test F1 (Dropout) | Precision | Recall | Accuracy | ROC AUC |
|---|---|---|---|---|---|---|
| AdaBoost | 0.866 ± 0.012 | 0.888 | 0.931 | 0.849 | 0.916 | 0.956 |
| Random Forest | 0.869 ± 0.011 | 0.880 | 0.944 | 0.824 | 0.912 | 0.957 |
| XGBoost | 0.880 ± 0.011 | **0.888** | 0.927 | 0.852 | 0.916 | 0.960 |
| LinearBoost | 0.847 ± 0.006 | 0.838 | 0.830 | 0.845 | 0.872 | 0.924 |
| Ensemble (mean) | — | 0.883 | 0.920 | 0.849 | 0.912 | 0.961 |

**How LinearBoost compares.**
- At enrolment (stage 1) it is competitive. It has the best CV F1 (0.714) and the highest Dropout recall (0.708), and it is within 0.001 of XGBoost on test F1 (0.7166 vs 0.7175). Most of the signal at this stage is roughly additive (tuition status, scholarship, course, application mode, age), which suits a linear learner.
- Once semester grades are available (stages 2 and 3), the tree models pull ahead by 2–5 F1 points and 0.03–0.05 AUC. They can capture threshold effects such as "approved units = 0 → very high risk" that a boosted linear model can only approximate.
- Its probabilities come from discrete ±1 votes, so its ROC AUC is the lowest at every stage even where its F1 is level.

On the other side, LinearBoost trains in seconds, which makes it the cheapest model to retrain, and its contributions are an exact additive decomposition.

> Note: the saved AdaBoost models were refit **without** `categorical_features` (see the refit todo). The CV column above re-fits that saved config, so it is lower than the notebook's CV, which used categorical trees (e.g. stage 2: 0.839 here vs 0.851 in the notebook).

## API (FastAPI)

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload          # http://127.0.0.1:8000/docs
```

CORS allows the Vite dev server (`http://localhost:5173`) by default. Set `ALLOWED_ORIGINS` to a comma-separated list to add the production frontend, e.g. `ALLOWED_ORIGINS="http://localhost:5173,https://app.example.com"`. The models and results are loaded once at startup. Run `python -m eval.run_bench` first so `/students` and `/metrics` have data; otherwise they return 503.

`stage` is 1 (at enrolment), 2 (after the 1st semester) or 3 (after the 2nd semester). `model` is `adaboost | rf | xgboost | linearboost | ensemble`. Feature names are the CSV column names with surrounding whitespace stripped, so `"Daytime/evening attendance"` has no trailing tab.

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | | `{status, models_loaded, results_loaded}` |
| `GET /schema/{stage}` | | `{stage, name, models, features: [{name, type: categorical\|binary\|numeric, default, options: [{value, label}] \| min, max, integer}]}` |
| `POST /predict` | `{stage, model, features: {name: value}}` | `{stage, model, p_dropout, label, contributions: [{feature, value}], others: {model: p_dropout}}` |
| `POST /whatif` | same as `/predict` | `{stage, model, p_before, changes: [{change, p_before, p_after, flips}]}` (top 3 that lower risk) |
| `GET /students` | `?stage=&model=&filter=all\|misclassified\|disagree&sort=risk\|row&limit=&offset=` | `{total, items: [{row, y_true, p_dropout, label, correct, p_by_model}]}` (test set) |
| `GET /students/{row}` | `?stage=` | `{row, stage, in_test_set, y_true, features, p_by_model}` (`features` can be POSTed straight to `/predict`) |
| `GET /metrics` | | contents of `results/metrics.json` |

- Validation: `features` must contain exactly the stage's features. Categorical and binary values must be codes seen in the data, and numeric values must lie within 10% of the observed range (whole numbers where the data is integer). Anything else returns 422 with a message naming each bad field.
- Contributions: a positive value pushes toward Dropout, sorted by |value|. AdaBoost gives α-weighted tree votes, LinearBoost its linear evidence, and RF, XGBoost and the ensemble the change in P(dropout) when that feature is reset to the training median or mode.
- Code-to-label maps for the dropdowns are in `src/labels.json`, taken from the UCI dataset page.

Run the tests with `pytest tests/`.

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
docs/architecture.md system-architecture paragraph for the report
train_linearboost.py tunes/trains LinearBoost
xgboost_scratch_mod.py tunes/trains XGBoost
```

## Environment

Tested with Python 3.15 and the versions pinned in `requirements.txt` (scikit-learn 1.9.1). The AdaBoost joblibs were saved with scikit-learn 1.8.0, and they load and predict identically on 1.9.1 (the bench reproduces the notebook scores exactly), so the loader silences sklearn's version warning. The Docker image should pin these same versions.
