# Student dropout risk – frontend

React 19 + Vite + TypeScript, styled with Tailwind v4 using the tweakcn **Catppuccin** theme (`src/index.css`), with charts in Recharts.
It talks to the FastAPI service in `api/` (on the `feature/api-linearboost` branch).

## Run

```bash
# terminal 1, repo root (on a checkout that has api/ and results/)
pip install -r requirements.txt
python -m eval.run_bench            # writes results/, needed by the students and comparison tabs
uvicorn api.main:app --reload       # http://127.0.0.1:8000

# terminal 2
cd frontend
npm install
npm run dev                         # http://localhost:5173
```

The API's default CORS rules already allow `localhost:5173` and `127.0.0.1:5173`. The API address can be changed in the sidebar (it is remembered per browser), or set at build time with `VITE_API_URL`.

`npm run build` writes a static site to `dist/`. `npm run lint` runs ESLint.

## What it does

The sidebar picks the **model** (XGBoost, AdaBoost, Random Forest, LinearBoost or the equal-weight Ensemble) and the **student's semester**. Every tab uses that choice.

| Tab | API | What you get |
|---|---|---|
| Upload CSV | `/schema/{stage}`, `/predict_batch` | Score a whole file (comma or semicolon separated). It shows a risk histogram, the flagged share, the mean risk, and accuracy against a `Target` column if the file has one. Rows that can't be scored are grouped by reason (e.g. a category code never seen in training). Results are sortable and filterable, can be downloaded as CSV, and **Explain** opens any row in manual entry. |
| Enter manually | `/predict`, `/whatif`, `/predict_batch` | A grouped form built from the schema. It shows the risk, what drives it, every model's score, the API's suggested changes and a live what-if editor. If Random Forest, XGBoost or the Ensemble return an all-zero explanation for the typical student, the page says why. |
| Test-set students | `/students`, `/students/{row}` | Browse the held-out test split for the semester. Filter to misclassified students or ones where the models disagree, open a student's record, then explain it. Any dataset row can be opened by number; training rows are labelled as such. |
| Model comparison | `/metrics` | A Recharts line chart of each metric across semesters, full metric tables (best score per column in bold) and confusion matrices for the selected model. |

There are light, dark and system themes (top right).

## Layout

```
src/lib/api.ts          typed API client (+ schema cache)
src/lib/constants.ts    models, stages, chart colours/shapes
src/lib/csv.ts          CSV parse / write / download
src/lib/useResource.ts  keyed async loader hook, safe localStorage
src/components/         sidebar, small UI pieces, Recharts charts
src/views/              one file per tab (+ the what-if panel)
```

The chart colours (`--series-*` in `index.css`) are Catppuccin hues adjusted to pass colour-blind separation checks in both light and dark mode. The theme's own `--chart-1..5` fail those checks. As secondary encoding, each model also has its own marker shape and the ensemble is a dashed neutral line.
