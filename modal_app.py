"""Serve the API and the web app from one Modal container.

Build the frontend first so it calls the API on the same URL, then serve or deploy:

    cd frontend && VITE_API_URL= npm run build && cd ..
    modal serve modal_app.py     # temporary URL, live-reloads
    modal deploy modal_app.py    # persistent URL
"""
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).parent
REMOTE = "/app"
DIST = "frontend/dist"
IGNORE = ["**/__pycache__", "**/*.pyc"]

if modal.is_local() and not (ROOT / DIST / "index.html").exists():
    raise SystemExit(f"{DIST} not found: run `VITE_API_URL= npm run build` in frontend/ first")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(requirements=[str(ROOT / "requirements.txt")])
    .add_local_dir(ROOT / "api", f"{REMOTE}/api", ignore=IGNORE)
    .add_local_dir(ROOT / "src", f"{REMOTE}/src", ignore=IGNORE)
    .add_local_dir(ROOT / "Models", f"{REMOTE}/Models")
    .add_local_dir(ROOT / "Processed_Datasets", f"{REMOTE}/Processed_Datasets")
    .add_local_dir(ROOT / "results", f"{REMOTE}/results")
    .add_local_dir(ROOT / DIST, f"{REMOTE}/{DIST}")
    .add_local_file(ROOT / "xgboost_scratch_mod.py", f"{REMOTE}/xgboost_scratch_mod.py")
)

app = modal.App("student-dropout-predictor")


def build_app(root):
    """The FastAPI app with the built frontend mounted at /."""
    sys.path.insert(0, str(root))
    from fastapi.staticfiles import StaticFiles

    from api.main import app as api

    # mounted after the API routes, so /health, /predict, ... still reach the API
    api.mount("/", StaticFiles(directory=Path(root) / DIST, html=True), name="ui")
    return api


# one container keeps costs bounded; it stays warm for 5 minutes after the last request
@app.function(image=image, max_containers=1, scaledown_window=300)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    return build_app(REMOTE)
