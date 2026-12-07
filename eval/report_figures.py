"""Recreate Figures 1-4 of the report and the single-tree baselines in Tables 2-4.

    pip install matplotlib
    python -m eval.report_figures                      # single tree on the shared folds (as run_bench)
    python -m eval.report_figures --stratified-tree    # single tree on StratifiedKFold(5, seed 420),
                                                       # the folds behind the current report's numbers

Writes
    results/figures/fig1_pipeline.png         end-to-end pipeline diagram
    results/figures/fig2_threshold.png        precision / recall / F1 vs threshold, XGBoost stage 3
    results/figures/fig3_roc_pr.png           ROC and precision-recall curves, XGBoost, every stage
    results/figures/fig4_importance.png       permutation importance, XGBoost, stages 1 and 3
    results/single_tree.json                  single-tree baseline per stage (CV-tuned max_depth)

Every number comes from the saved models in Models/ and the fixed split in src/loading.py.
The single tree is tuned with the same 5-fold CV (seed 420) as the other models, on the
grid used in AdaBoost_and_TreeBaseline.ipynb.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_curve,  # noqa: E402
                             precision_score, recall_score, roc_auc_score, roc_curve)

from src.loading import (CV_SEED, POS_LABEL, RESULTS_PATH, STAGES, categorical_indices,  # noqa: E402
                         feature_columns, load_split, public_name)
from src.models import MyDecisionTree  # noqa: E402
from src.predict import predict_frame  # noqa: E402
from xgboost_scratch_mod import cross_validate  # noqa: E402

FIG_DIR = os.path.join(RESULTS_PATH, "figures")
STAGE_LABELS = {1: "Stage 1 (enrolment)", 2: "Stage 2 (after sem 1)", 3: "Stage 3 (after sem 2)"}
STAGE_COLORS = {1: "#e07b39", 2: "#8fb3e0", 3: "#1f4e9c"}
TREE_DEPTHS = [5, 8, 10, 20, 30, 50, 100]  # grid from AdaBoost_and_TreeBaseline.ipynb
PERM_REPEATS, PERM_SEED, TOP_K = 5, 0, 10


def _test_scores(stage, model="xgboost"):
    _, X_test, _, y_test = load_split(stage)
    y = (y_test.values == POS_LABEL).astype(int)
    return X_test, y, predict_frame(stage, model, X_test)


# --------------------------------------------------------------------------- Figure 1
def fig1_pipeline():
    top = [("Raw data", "UCI 697\n4,424 students"),
           ("Drop “Enrolled”", "3,630 students\n39% Dropout"),
           ("3 stage datasets", "24 / 30 / 36\nfeatures"),
           ("Stratified split", "80/20, seed 67\n(same for all)"),
           ("Grid search", "5-fold CV, seed 420\nF1 on Dropout")]
    bottom = [("React web app", "nginx, Docker\nCI on every push", "serve"),
              ("FastAPI", "validation,\npredict, what-if", "serve"),
              ("Saved models", ".joblib\n6 families × 3 stages", "serve"),
              ("Test evaluation", "once, 726 students\nrun_bench.py", "train"),
              ("Refit", "best config on\nfull training set", "train")]
    fill = {"train": "#dce6f5", "serve": "#fbe0cf"}
    w, h, gap = 1.7, 1.0, 0.45
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(-0.1, 5 * w + 4 * gap + 0.1)
    ax.set_ylim(-0.45, 2 * h + 1.15)
    ax.axis("off")

    def box(i, y, title, sub, kind):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fill[kind], ec="#2f4b7c", lw=1.1))
        ax.text(x + w / 2, y + h * 0.7, title, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", fontsize=7, color="#333")

    y_top, y_bot = h + 0.75, 0.0
    for i, (t, s) in enumerate(top):
        box(i, y_top, t, s, "train")
        if i < 4:
            x0 = i * (w + gap) + w
            ax.annotate("", (x0 + gap, y_top + h / 2), (x0, y_top + h / 2),
                        arrowprops=dict(arrowstyle="->", color="#2f4b7c"))
    for i, (t, s, k) in enumerate(bottom):
        box(i, y_bot, t, s, k)
        if i < 4:
            x0 = i * (w + gap) + w
            ax.annotate("", (x0, y_bot + h / 2), (x0 + gap, y_bot + h / 2),
                        arrowprops=dict(arrowstyle="->", color="#2f4b7c"))
    xr = 4 * (w + gap) + w / 2
    ax.annotate("", (xr, y_bot + h), (xr, y_top), arrowprops=dict(arrowstyle="->", color="#2f4b7c"))
    ax.text(0, y_top + h + 0.12, "Training (offline)", fontsize=8, style="italic", color="#2f4b7c")
    ax.text(2 * (w + gap), y_bot - 0.3, "Serving (Docker)", fontsize=8, style="italic", color="#b5652b")
    _save(fig, "fig1_pipeline.png")


# --------------------------------------------------------------------------- Figure 2
def fig2_threshold():
    _, y, p = _test_scores(3)
    ts = np.round(np.arange(0.05, 0.951, 0.01), 2)
    prec = [precision_score(y, p >= t, zero_division=1) for t in ts]
    rec = [recall_score(y, p >= t) for t in ts]
    f1 = [f1_score(y, p >= t) for t in ts]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(ts, prec, color="#1f4e9c", lw=2, label="Precision")
    ax.plot(ts, rec, color="#e07b39", lw=2, label="Recall")
    ax.plot(ts, f1, color="#333", lw=2, ls="--", label="F1")
    ax.axvline(0.5, color="#888", ls=":", lw=1)
    ax.set(xlabel="Decision threshold", ylabel="Score", ylim=(0.5, 1.0),
           title="XGBoost, stage 3: effect of the threshold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    _save(fig, "fig2_threshold.png")
    for t in (0.3, 0.4, 0.5):
        tp = int(((p >= t) & (y == 1)).sum())
        fp = int(((p >= t) & (y == 0)).sum())
        print(f"  threshold {t}: {tp} dropouts caught, {fp} false alarms, F1 {f1_score(y, p >= t):.3f}")


# --------------------------------------------------------------------------- Figure 3
def fig3_roc_pr():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for stage in STAGES:
        _, y, p = _test_scores(stage)
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, color=STAGE_COLORS[stage], lw=1.8,
                label=f"{STAGE_LABELS[stage]}, AUC {roc_auc_score(y, p):.3f}")
        pr, rc, _ = precision_recall_curve(y, p)
        a2.plot(rc, pr, color=STAGE_COLORS[stage], lw=1.8, label=STAGE_LABELS[stage].split(",")[0])
    a1.plot([0, 1], [0, 1], color="#999", ls="--", lw=0.8)
    a1.set(xlabel="False-alarm rate (1 - specificity)", ylabel="Recall (dropouts caught)", title="ROC curve")
    a2.axhline(y.mean(), color="#999", ls="--", lw=0.8, label=f"Chance ({y.mean():.0%} dropout)")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve", ylim=(0, 1.02))
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend(loc="lower right" if a is a1 else "lower left", fontsize=8)
    _save(fig, "fig3_roc_pr.png")


# --------------------------------------------------------------------------- Figure 4
def permutation_importance(stage):
    X_test, y, p = _test_scores(stage)
    base = roc_auc_score(y, p)
    rng = np.random.default_rng(PERM_SEED)
    out = {}
    for col in feature_columns(stage):
        drops = []
        for _ in range(PERM_REPEATS):
            Xp = X_test.copy()
            Xp[col] = rng.permutation(Xp[col].values)
            drops.append(base - roc_auc_score(y, predict_frame(stage, "xgboost", Xp)))
        out[public_name(col)] = (float(np.mean(drops)), float(np.std(drops)))
    return sorted(out.items(), key=lambda kv: kv[1][0], reverse=True)[:TOP_K]


def fig4_importance():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, stage, title in ((axes[0], 1, "Stage 1 (enrolment)"), (axes[1], 3, "Stage 3 (after sem 2)")):
        imp = permutation_importance(stage)[::-1]
        names = [n for n, _ in imp]
        ax.barh(names, [m for _, (m, _) in imp], xerr=[s for _, (_, s) in imp],
                color=STAGE_COLORS[stage], ecolor="black")
        ax.set(xlabel="Drop in test ROC-AUC when shuffled", title=f"XGBoost, {title}")
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="x", alpha=0.3)
        print(f"  stage {stage} top feature: {imp[-1][0]} ({imp[-1][1][0]:.3f})")
    _save(fig, "fig4_importance.png")


# --------------------------------------------------------------------------- single tree
def _tree_cv(X, y, depth, cats, stratified):
    if not stratified:  # same folds as every other model (xgboost_scratch_mod.cross_validate)
        return cross_validate(lambda: MyDecisionTree(max_depth=depth, categorical_features=cats),
                              X, y, k=5, seed=CV_SEED)
    X, y = np.asarray(X), np.asarray(y)
    folds = StratifiedKFold(5, shuffle=True, random_state=CV_SEED).split(X, y)
    return [f1_score(y[va], MyDecisionTree(max_depth=depth, categorical_features=cats)
                     .fit(X[tr], y[tr]).predict(X[va]), pos_label=POS_LABEL) for tr, va in folds]


def single_tree_baselines(stratified=False):
    results = {}
    for stage in STAGES:
        X_train, X_test, y_train, y_test = load_split(stage)
        cats = categorical_indices(stage)
        cv = {}
        for d in TREE_DEPTHS:
            s = _tree_cv(X_train, y_train, d, cats, stratified)
            cv[d] = (float(np.mean(s)), float(np.std(s)))
        best = max(cv, key=lambda d: cv[d][0])
        tree = MyDecisionTree(max_depth=best, categorical_features=cats).fit(X_train.to_numpy(), y_train.to_numpy())
        y_pred = tree.predict(X_test.to_numpy())
        p = tree.predict_proba(X_test.to_numpy())[:, list(tree.classes_).index(POS_LABEL)]
        results[str(stage)] = {
            "max_depth": best, "cv_f1_mean": cv[best][0], "cv_f1_std": cv[best][1],
            "f1_dropout": f1_score(y_test, y_pred, pos_label=POS_LABEL),
            "precision": precision_score(y_test, y_pred, pos_label=POS_LABEL),
            "recall": recall_score(y_test, y_pred, pos_label=POS_LABEL),
            "accuracy": accuracy_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test == POS_LABEL, p),
            "cv_by_depth": {str(d): v[0] for d, v in cv.items()},
            "folds": "StratifiedKFold(5, shuffle, seed 420)" if stratified else "shared folds (seed 420)",
        }
        r = results[str(stage)]
        print(f"  stage {stage}: depth {best}, CV F1 {r['cv_f1_mean']:.3f} ± {r['cv_f1_std']:.3f}, "
              f"test F1 {r['f1_dropout']:.3f}, P {r['precision']:.3f}, R {r['recall']:.3f}, "
              f"acc {r['accuracy']:.3f}, AUC {r['roc_auc']:.3f}")
    with open(os.path.join(RESULTS_PATH, "single_tree.json"), "w") as f:
        json.dump(results, f, indent=2)


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=200)
    plt.close(fig)
    print(f"wrote results/figures/{name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stratified-tree", action="store_true",
                        help="tune the single tree on StratifiedKFold instead of the shared folds")
    args = parser.parse_args()
    fig1_pipeline()
    fig2_threshold()
    fig3_roc_pr()
    fig4_importance()
    print("single-tree baselines (5-fold CV over max_depth):")
    single_tree_baselines(stratified=args.stratified_tree)
