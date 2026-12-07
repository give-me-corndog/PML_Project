"""Score the from-scratch SVM on the same fixed split and CV folds as eval.run_bench.

    python -m eval.run_svm_bench            # test metrics + 5-fold CV of the saved config
    python -m eval.run_svm_bench --no-cv    # test-set metrics only

Writes (the SVM is kept out of the ensemble, so the main results files are NOT touched)
    results/svm_metrics.json     per stage: test metrics, CV mean/std, saved hyperparameters
    results/svm_comparison.md    SVM next to the saved models, same tables as comparison.md
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np


from eval.run_bench import DISPLAY, score
from src.loading import CV_SEED, RESULTS_PATH, STAGE_NAMES, STAGES, dropout_col, load_split
from src.svm import MySVMClassifier
from train_svm import svm_path
from xgboost_scratch_mod import cross_validate


def run(do_cv=True):
    out = {"meta": {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cv": {"k": 5, "seed": CV_SEED, "metric": "f1_dropout"},
        "stages": {str(s): STAGE_NAMES[s] for s in STAGES},
    }, "stages": {}}
    for stage in STAGES:
        X_train, X_test, y_train, y_test = load_split(stage)
        model = joblib.load(svm_path(stage))
        p = model.predict_proba(X_test.values)[:, dropout_col(model)]
        m = score(y_test.values, p)
        m["params"] = {"C": model.C, "gamma": model.gamma, "gamma_abs": float(model.gamma_)}
        m["n_support"] = model.n_support_
        m["cv_f1_mean"] = m["cv_f1_std"] = None
        if do_cv:
            t0 = time.time()
            scores = cross_validate(lambda: MySVMClassifier(**model.get_params()),
                                    X_train, y_train, k=5, seed=CV_SEED)
            m["cv_f1_mean"], m["cv_f1_std"] = float(np.mean(scores)), float(np.std(scores))
            print(f"  stage {stage} CV {m['cv_f1_mean']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        out["stages"][str(stage)] = {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                     for k, v in m.items()}
        print(f"stage {stage} SVM test F1 {m['f1_dropout']:.4f}  acc {m['accuracy']:.4f}  "
              f"auc {m['roc_auc']:.4f}", flush=True)

    os.makedirs(RESULTS_PATH, exist_ok=True)
    with open(os.path.join(RESULTS_PATH, "svm_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(RESULTS_PATH, "svm_comparison.md"), "w") as f:
        f.write(comparison_markdown(out))
    print(f"Wrote {RESULTS_PATH}/svm_metrics.json and svm_comparison.md")
    return out


def comparison_markdown(out):
    """SVM rows next to the saved models from results/metrics.json (read only)."""
    with open(os.path.join(RESULTS_PATH, "metrics.json")) as f:
        saved = json.load(f)["stages"]
    lines = []
    for stage in STAGES:
        s = str(stage)
        lines += [f"### Stage {stage}: {STAGE_NAMES[stage]}", "",
                  "| Model | CV F1 (mean ± std) | Test F1 (Dropout) | Precision | Recall | Accuracy | ROC AUC |",
                  "|---|---|---|---|---|---|---|"]
        rows = [("SVM (RBF, scratch)", out["stages"][s])]
        rows += [(DISPLAY[n], saved[s][n]) for n in ("adaboost", "rf", "xgboost", "linearboost")]
        for name, m in rows:
            cv = "—" if m["cv_f1_mean"] is None else f"{m['cv_f1_mean']:.3f} ± {m['cv_f1_std']:.3f}"
            lines.append(f"| {name} | {cv} | {m['f1_dropout']:.3f} | {m['precision']:.3f} | "
                         f"{m['recall']:.3f} | {m['accuracy']:.3f} | {m['roc_auc']:.3f} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cv", action="store_true", help="skip re-running 5-fold CV")
    run(do_cv=not ap.parse_args().no_cv)
