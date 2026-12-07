*Note: The project report is at [`report/PML-Group-Report.pdf`](report/PML-Group-Report.pdf).*

# Student Dropout Predictor

Predicts the chance that a university student drops out, using machine-learning models written from scratch (no off-the-shelf XGBoost or Random Forest libraries; AdaBoost uses scikit-learn's boosting loop around our own decision tree). The project has three parts:

- **Models** trained on the UCI *Predict Students' Dropout and Academic Success* dataset (id 697).
- **A FastAPI service** (`api/`) that loads the saved models and serves predictions, explanations, what-if scenarios and benchmark results.
- **A React web app** (`frontend/`) for scoring a CSV of students, entering one student by hand, browsing the held-out test set and comparing models.

**Live demo:** https://vyoj--student-dropout-predictor-web.us-east.modal.run (deployed on Modal with `modal deploy modal_app.py`; the first request after an idle period takes a minute while the container starts).

## The models

| Model | Notes |
|---|---|
| XGBoost | Gradient-boosted trees (`xgboost_scratch_mod.py`) |
| AdaBoost | Boosted categorical-aware decision trees |
| Random Forest | Bagged decision trees |
| LinearBoost | AdaBoost over SEFR linear learners (`src/linearboost.py`) |

A from-scratch **logistic regression** (`src/logreg.py`, trained by `train_logreg.py`) is included as a baseline. It one-hot encodes the categorical features, standardises the numeric ones, and is fitted by Newton's method with an L2 penalty. It appears in the benchmark results (`results/`) for comparison only: the app, the API and the ensemble do not use it.

A from-scratch **CatBoost** (`src/catboost.py`, `train_catboost.py`) is scored separately with `python -m eval.run_catboost_bench` and is not used by the app or the ensemble.

A from-scratch **RBF SVM** with its own SMO solver (`src/svm.py`, `train_svm.py`) is scored separately with `python -m eval.run_svm_bench` and is not used by the app or the ensemble.

Two simple baselines set the floor: a **majority-class** predictor and a **single custom decision tree** with `max_depth` tuned by 5-fold CV (`python -m eval.report_figures`).

Each model is trained for three **stages**, which decide which features are available:

| Stage | Name in the UI | Data used |
|---|---|---|
| 1 | 1st semester | Enrolment data only |
| 2 | 2nd semester | Enrolment data plus 1st-semester results |
| 3 | 3rd semester onwards | Enrolment data plus 1st and 2nd-semester results |

A prediction is a risk score between 0 and 1. A score of 0.5 or higher is labelled **Dropout**, otherwise **Graduate**. The scores are not calibrated probabilities.

## Repository layout

```
api/                FastAPI app (main.py) and request/response schemas
src/                Model loading, prediction, what-if engine, from-scratch models, labels.json
eval/run_bench.py   Scores every saved model on one fixed split and writes results/
eval/run_svm_bench.py, eval/run_catboost_bench.py   Same, for the SVM and CatBoost
eval/fairness.py    Bias audit and failure cases from the test-set predictions
eval/report_figures.py   Recreates the report's Figures 1-4 and the single-tree baseline
xgboost_scratch_mod.py   From-scratch XGBoost (also needed to load the saved XGBoost models)
train_*.py          Training scripts (LinearBoost, logistic regression, SVM, CatBoost)
*.ipynb             DataCleaning, AdaBoost + single tree, Random Forest notebooks
Raw_Dataset/        UCI data.csv (input to DataCleaning.ipynb)
Models/             Saved .joblib models, one per model and stage
Processed_Datasets/ Cleaned CSVs for each stage
results/            metrics.json, test_predictions.csv, comparison.md, fairness and figures
frontend/           React + Vite + TypeScript web app
tests/              pytest tests for the API, LinearBoost, logistic regression, SVM and CatBoost
modal_app.py        Cloud deployment on Modal
report/             Final project report (PDF)
.github/workflows/  CI pipeline (GitHub Actions)
Dockerfile, docker-compose.yml   Container setup
```

## Requirements

- **Python 3.12**
- **Node.js 20.19+ or 22.12+** (the frontend uses Vite 8)
- **Docker Desktop** (only for the Docker route)

## Quick start with Docker

From the repo root:

```bash
docker compose up --build
```

Then open **http://127.0.0.1:5180**. The API docs are at http://127.0.0.1:8000/docs.

The first build takes a few minutes. The web container waits for the API's health check, and the API needs up to a minute to load its 12 models. Stop everything with `docker compose down`.

Docker notes:

- The image contains `Models/`, `Processed_Datasets/` and `results/` as they were when you built it. After regenerating `results/` or retraining a model, rebuild with `docker compose up --build`.
- The frontend has the API address baked in at build time. It must be an address your **browser** can reach, so use the published port (`http://127.0.0.1:8000`), not the service name `api`.
- If you change the web port in `docker-compose.yml`, change `ALLOWED_ORIGINS` to match. Both can be overridden without editing the file:

  PowerShell:
  ```powershell
  $env:ALLOWED_ORIGINS="http://localhost:8080"; $env:VITE_API_URL="http://127.0.0.1:8000"; docker compose up --build
  ```
  macOS / Linux:
  ```bash
  ALLOWED_ORIGINS=http://localhost:8080 VITE_API_URL=http://127.0.0.1:8000 docker compose up --build
  ```

## Quick start without Docker

You need two terminals.

### 1. Backend (repo root)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn api.main:app --reload
```

The API runs at http://127.0.0.1:8000 (docs at `/docs`). If `results/` is missing or out of date, generate it first:

```bash
python -m eval.run_bench            # full run, includes 5-fold CV (a few minutes)
python -m eval.run_bench --no-cv    # test-set metrics only, much faster
```

The Test-set students and Model comparison tabs need `results/`. The other tabs work without it.

For the bias audit and failure cases, run `python -m eval.fairness` after `eval.run_bench`. It writes `results/fairness.md`, `results/fairness.csv` and `results/failure_cases.md`.

### 2. Frontend (`frontend/`)

```bash
cd frontend
npm install
npm run dev
```

Open the URL Vite prints (normally http://localhost:5173).

Run Vite on a different port, for example 5180:

```bash
npm run dev -- --host 127.0.0.1 --port 5180 --strictPort
```

The API only accepts browser requests from origins it knows about. It allows `http://localhost:5173` and `http://127.0.0.1:5173` by default. For any other port or host, set `ALLOWED_ORIGINS` before starting uvicorn:

```powershell
# PowerShell
$env:ALLOWED_ORIGINS="http://localhost:5180,http://127.0.0.1:5180"
uvicorn api.main:app --reload
```
```cmd
:: cmd
set ALLOWED_ORIGINS=http://localhost:5180,http://127.0.0.1:5180
uvicorn api.main:app --reload
```
```bash
# macOS / Linux
ALLOWED_ORIGINS=http://localhost:5180,http://127.0.0.1:5180 uvicorn api.main:app --reload
```

### Other frontend commands

| Command | What it does |
|---|---|
| `npm run build` | Type-checks (`tsc -b`) and writes a static site to `frontend/dist/` |
| `npm run preview` | Serves the built site locally |
| `npm run lint` | Runs ESLint |

The frontend talks to `http://127.0.0.1:8000` by default. To use another address, set `VITE_API_URL` when starting or building it (for example `VITE_API_URL=http://myhost:8000 npm run dev`).

## Running the tests

From the repo root, with the backend dependencies installed:

```bash
pytest
```

`tests/test_api.py` starts the real app, so it needs the models, datasets and `results/` in place.

### Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request to `main`:

1. **Backend tests**: installs `requirements.txt` on Python 3.12 and runs `pytest`.
2. **Frontend lint and build**: runs `npm ci`, `npm run lint` and `npm run build` on Node 22.
3. **Docker build and smoke test**: runs only if the first two pass. Builds both images with Docker Compose, starts the API and waits for `/health` to report healthy.

Results appear in the repository's **Actions** tab.

## Frontend guide

The app has a sidebar and four tabs. Tabs are linked by the URL hash (`#csv`, `#manual`, `#students`, `#metrics`), so you can bookmark them.

### Sidebar

- **Model**: XGBoost, AdaBoost, Random Forest or LinearBoost. Every tab uses the selected model.
- **Student's semester**: which stage's models and features to use. Every tab uses this choice.
- **Connection status**: a line under the model path shows "Connected: N models loaded", or an error if the API can't be reached. It also warns when the benchmark results are missing.
- **Theme** (top right): light, dark or system.

Your model, semester and theme are saved in the browser.

### Upload CSV

Score a whole file of students at once.

1. Choose or drop a CSV (comma or semicolon separated). The column headings must match the dataset's. Only the columns needed for the selected semester are used, and any others are ignored. A `Target` column is optional.
2. The page confirms how many students are ready, or lists the missing columns.
3. Click **Predict for all rows**.

You get the share of students flagged, the mean risk, a histogram of risk scores and, if the file has a `Target` column, how often the predictions match it. The table can be sorted by risk or file order, filtered to flagged students and downloaded as a CSV. Click **Explain** on any row to open that student in manual entry.

Rows that can't be scored are grouped by reason, for example a category code the models never saw in training. Raw `data.csv` rows can contain such codes.

If you change the model, semester or file after a run, the page asks you to predict again.

### Enter manually

Score one student.

- The form is built from the API's schema and grouped (personal, application and course, family background, finances, economy, semester results). Categorical fields show readable labels.
- It starts from the **typical student**: the training median for numbers and the most common value for categories. Fields you change are highlighted. **Reset to typical student** puts everything back.
- Click **Predict** to see:
  - the risk percentage, a meter with the 50% threshold marked, and the predicted label;
  - **What drives this prediction**: bars for the top features. Red pushes toward dropout and green toward graduating. How the bars are computed depends on the model: weighted tree votes for AdaBoost, weighted linear evidence for LinearBoost, and for Random Forest and XGBoost, the change in risk when a feature is reset to the typical student's value. Bar scales differ between models, so only compare bars within one result. If the student matches the typical student on every feature that matters, those two models show all-zero bars, and the page says so;
  - **Every model on this student**: the risk from all four models;
  - **Changes that would lower the risk**: the API's top suggestions, such as bringing tuition fees up to date or passing one more unit, with the new risk and whether it flips the prediction to Graduate;
  - **Try your own what-if**: edit tuition status, scholarship, debt, approved units and grades, and the risk is re-scored live. If you raise approved units from 0, also set that semester's grade.
- If you change the model or semester after predicting, the result stays on screen with a notice. Click the link in it to predict again with the new choice.

These suggestions describe what the model associates with lower risk. They are not guaranteed outcomes.

### Test-set students

Browse the held-out test split (20% of the data, stratified, the same for every model) for the selected semester.

- Filter by **All**, **Misclassified** or **Models disagree** (the four base models don't all predict the same label).
- Sort by highest risk or dataset row.
- **Models flagging** shows how many of the four base models score the student at 50% or higher. Hover for each model's score.
- Click a row to open its record: all model scores, every feature, and an **Explain & try what-ifs** button that opens it in manual entry.
- Type any dataset row number into the box to open it. Rows that aren't in the test set are labelled as training rows, and their scores are optimistic because the models saw them during training.

### Model comparison

- A line chart of one metric across the three semesters for each model. Switch between test F1, cross-validated F1, precision, recall, accuracy and ROC AUC.
- A full table per semester, with the best score in each column in bold. The semester you selected is marked.
- Confusion matrices for the selected model, one per semester.

All metrics are for the Dropout class and come from `results/metrics.json`.

### Frontend code layout

```
frontend/src/
  main.tsx, App.tsx       Entry point, tabs, theme, shared model/semester state
  index.css               Catppuccin theme (tweakcn) and component styles (Tailwind v4)
  lib/api.ts              Typed API client and schema cache
  lib/constants.ts        Models, stages, what-if levers, chart colours and shapes
  lib/csv.ts              CSV parsing, writing and download
  lib/useResource.ts      Keyed async loader hook, safe localStorage helpers
  components/             Sidebar, small UI pieces, Recharts charts
  views/                  One file per tab, plus the what-if panel
```

## API overview

Interactive docs are at `/docs` when the API is running.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, number of models loaded, whether results are loaded |
| `GET /schema/{stage}` | Features for a stage: type, bounds, default, readable options |
| `POST /predict` | Risk, label, feature contributions and every other model's risk for one student |
| `POST /whatif` | Up to three single changes that lower the student's risk |
| `POST /predict_batch` | Score up to 5000 rows at once. Bad rows return an error instead of failing the request |
| `GET /students` | Test-set students (filter, sort, page) |
| `GET /students/{row}` | One dataset row's features, ready to send to `/predict`, with every model's score |
| `GET /metrics` | Benchmark results |

Requests are validated against the stage's schema: every feature must be present, categorical values must be known codes, and numbers must be within 10% of the observed range.

## Troubleshooting

- **White screen, or "Expected a JavaScript-or-Wasm module script ... application/octet-stream":** something other than Vite is answering on that port. Check what is listening (`netstat -ano | findstr LISTENING | findstr 5173`), stop stray servers, and open the exact URL that `npm run dev` prints. Use `localhost` rather than `127.0.0.1` unless you started Vite with `--host 127.0.0.1`.
- **"Cannot reach the API" while the API logs show 200 responses:** this is almost always a CORS block, because the app shows the same message for any failed request. Open the browser console (F12) to confirm, and add the page's exact origin to `ALLOWED_ORIGINS`.
- **Test-set students or Model comparison tabs show a 503 or "results not generated":** run `python -m eval.run_bench` and restart the API.
- **Docker build fails at `npm run build`:** the build type-checks, which the dev server doesn't. Fix the reported TypeScript error.
- **"Port is already allocated":** stop your local uvicorn and Vite before using Docker. They use the same ports.

## Reproducing the results from scratch

Run every command from the repo root, with `requirements.txt` installed (Python 3.12). All scripts share the split settings in `src/loading.py` (`TEST_SIZE`, `SPLIT_SEED`, `CV_SEED`), so their scores are comparable.

| Step | Command |
|---|---|
| 1. Prepare the data | Put `data.csv` in `Raw_Dataset/` (see [Data](#data)), then run `DataCleaning.ipynb`. It removes the Enrolled students and writes the three stage datasets to `Processed_Datasets/` |
| 2. Retrain AdaBoost | Run `AdaBoost_and_TreeBaseline.ipynb` |
| 3. Retrain Random Forest | Run `RandomForest.ipynb` |
| 4. Retrain XGBoost | `python xgboost_scratch_mod.py` |
| 5. Retrain LinearBoost | `python train_linearboost.py` |
| 6. Retrain logistic regression | `python train_logreg.py` |
| 7. Retrain the SVM | `python train_svm.py` |
| 8. Retrain CatBoost | `python train_catboost.py` |
| 9. Results tables (report Tables 2-4) | `python -m eval.run_bench`, `python -m eval.run_svm_bench`, `python -m eval.run_catboost_bench` |
| 10. Bias audit and failure cases (Tables 6-7) | `python -m eval.fairness` |
| 11. Figures 1-4 and the single-tree baseline | `pip install matplotlib` (tested with 3.11.2), then `python -m eval.report_figures --stratified-tree`. Writes `results/figures/` and `results/single_tree.json` |
| 12. Tests | `pytest -q` |

Steps 2-8 overwrite the saved models in `Models/`. To reproduce the report's numbers without retraining, skip them and run steps 9-11 on the models already in the repo. After retraining, restart the API (or rebuild the Docker image) so it serves the new models.

The report's single-tree numbers use stratified 5-fold CV (seed 420), hence `--stratified-tree`. Without the flag, the tree is tuned on the same (non-stratified) folds as the other models, which gives slightly different numbers.

**Seeds.** The train/test split uses seed 67 (stratified 80/20), cross-validation uses seed 420, and permutation importance uses seed 0, so every number is deterministic.

**Hardware.** Everything runs on a laptop CPU with no GPU. The benchmark with 5-fold CV takes a few minutes and the figure script about 15 seconds on an Apple M-series laptop. Retraining runs the full hyperparameter grids (listed in the report, Appendix C) and takes longer.

## Data

UCI Machine Learning Repository, *Predict Students' Dropout and Academic Success* (dataset 697): https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success (Realinho et al., 2022, *Data* 7(11), 146, https://doi.org/10.3390/data7110146). It is licensed CC BY 4.0.

A copy of `data.csv` (about 0.5 MB) and the three processed stage CSVs are kept in the repo because the API, the tests and the Docker image need them to run. To start from the original source, download `data.csv` from the link above into `Raw_Dataset/`.

Category labels in `src/labels.json` come from the dataset's variable descriptions. Occupation codes were not machine-checked, and any code missing from the map is shown as "Code <n>".
