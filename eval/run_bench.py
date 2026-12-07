"""Score every saved model on one fixed split and write the results files.

    python -m eval.run_bench            # full run, including 5-fold CV of each saved config (~ a few min)
    python -m eval.run_bench --no-cv    # test-set metrics only

Writes
    results/metrics.json           {"meta": {...}, "stages": {"1": {"adaboost": {...}, ...}, ...}}
    results/test_predictions.csv   row, stage, y_true, p_<model>, pred_<model>   (row = CSV row index)
    results/comparison.md          markdown tables of the above

Baselines (BASELINE_MODELS in src/loading.py, e.g. logistic regression) are scored and written
alongside the other models, but they are not part of the ensemble and the app does not use them.
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src.loading import (BASE_MODELS, BASELINE_MODELS, CV_SEED, NEG_LABEL, POS_LABEL, RESULTS_PATH,
                         SPLIT_SEED, STAGE_NAMES, STAGES, TEST_SIZE, dropout_col, feature_columns,
                         load_model, load_split)
from src.predict import MODEL_NAMES, label_for, load_models, predict_frame
from xgboost_scratch_mod import cross_validate

DISPLAY = {"adaboost": "AdaBoost", "rf": "Random Forest", "xgboost": "XGBoost",
           "linearboost": "LinearBoost", "ensemble": "Ensemble (mean)",
           "logreg": "Logistic Regression (baseline)"}


def score(y_true, p):
    y_pred = np.where(p >= 0.5, POS_LABEL, NEG_LABEL)
    cm = confusion_matrix(y_true, y_pred, labels=[POS_LABEL, NEG_LABEL])
    return {
        "f1_dropout": f1_score(y_true, y_pred, pos_label=POS_LABEL),
        "precision": precision_score(y_true, y_pred, pos_label=POS_LABEL),
        "recall": recall_score(y_true, y_pred, pos_label=POS_LABEL),
        "accuracy": accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true == POS_LABEL, p),
        "confusion_matrix": {"labels": [POS_LABEL, NEG_LABEL], "matrix": cm.tolist()},
    }


def run(do_cv=True):
    models = dict(load_models())
    # baselines are loaded here only, so the app's model list and the ensemble never see them
    models.update({(name, stage): load_model(name, stage) for name in BASELINE_MODELS for stage in STAGES})
    metrics, pred_frames = {}, []
    for stage in STAGES:
        X_train, X_test, y_train, y_test = load_split(stage)
        frame = pd.DataFrame({"row": X_test.index, "stage": stage, "y_true": y_test.values})
        metrics[str(stage)] = {}
        for name in MODEL_NAMES + BASELINE_MODELS:
            if name in BASELINE_MODELS:
                est = models[(name, stage)]
                p = est.predict_proba(X_test[feature_columns(stage)].to_numpy(dtype=float))[:, dropout_col(est)]
            else:
                p = predict_frame(stage, name, X_test)
            frame[f"p_{name}"] = p
            frame[f"pred_{name}"] = [label_for(v) for v in p]
            m = score(y_test.values, p)

            m["cv_f1_mean"] = m["cv_f1_std"] = None
            if do_cv and name in BASE_MODELS + BASELINE_MODELS:
                t0 = time.time()
                est = models[(name, stage)]
                scores = cross_validate(lambda: clone(est), X_train, y_train, k=5, seed=CV_SEED)
                m["cv_f1_mean"], m["cv_f1_std"] = float(np.mean(scores)), float(np.std(scores))
                print(f"  stage {stage} {name:<11} CV {m['cv_f1_mean']:.4f} ({time.time() - t0:.0f}s)",
                      flush=True)
            metrics[str(stage)][name] = {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                         for k, v in m.items()}
            print(f"stage {stage} {name:<11} test F1 {m['f1_dropout']:.4f}  acc {m['accuracy']:.4f}  "
                  f"auc {m['roc_auc']:.4f}", flush=True)
        pred_frames.append(frame)

    os.makedirs(RESULTS_PATH, exist_ok=True)
    out = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "split": {"test_size": TEST_SIZE, "random_state": SPLIT_SEED, "stratified": True},
            "cv": {"k": 5, "seed": CV_SEED, "metric": "f1_dropout",
                   "note": "CV re-fits each saved config on the training split; not run for the ensemble"},
            "stages": {str(s): STAGE_NAMES[s] for s in STAGES},
            "models": {m: DISPLAY[m] for m in MODEL_NAMES + BASELINE_MODELS},
            "baselines": BASELINE_MODELS,
        },
        "stages": metrics,
    }
    with open(os.path.join(RESULTS_PATH, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    pd.concat(pred_frames).to_csv(os.path.join(RESULTS_PATH, "test_predictions.csv"), index=False)
    with open(os.path.join(RESULTS_PATH, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(comparison_markdown(out))
    print(f"Wrote results to {RESULTS_PATH}/")
    return out


def comparison_markdown(out):
    lines = []
    if out["meta"].get("baselines"):
        names = ", ".join(DISPLAY[b] for b in out["meta"]["baselines"])
        lines += [f"Baselines for comparison, not part of the ensemble: {names}.", ""]
    for stage, per_model in out["stages"].items():
        lines += [f"### Stage {stage}: {out['meta']['stages'][stage]}", "",
                  "| Model | CV F1 (mean ± std) | Test F1 (Dropout) | Precision | Recall | Accuracy | ROC AUC |",
                  "|---|---|---|---|---|---|---|"]
        best = max(per_model.values(), key=lambda m: m["f1_dropout"])["f1_dropout"]
        for name, m in per_model.items():
            cv = "—" if m["cv_f1_mean"] is None else f"{m['cv_f1_mean']:.3f} ± {m['cv_f1_std']:.3f}"
            f1 = f"{m['f1_dropout']:.3f}"
            f1 = f"**{f1}**" if m["f1_dropout"] == best else f1
            lines.append(f"| {DISPLAY[name]} | {cv} | {f1} | {m['precision']:.3f} | {m['recall']:.3f} | "
                         f"{m['accuracy']:.3f} | {m['roc_auc']:.3f} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cv", action="store_true", help="skip re-running 5-fold CV")
    run(do_cv=not ap.parse_args().no_cv)
