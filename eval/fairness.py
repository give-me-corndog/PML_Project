"""Bias audit and failure-case analysis on the test split.

Uses the predictions in results/test_predictions.csv, so run eval.run_bench first.

    python -m eval.fairness
"""
import os

import numpy as np
import pandas as pd

from src.loading import POS_LABEL, RESULTS_PATH, STAGE_NAMES, load_stage_df

MODELS = {"xgboost": "XGBoost", "adaboost": "AdaBoost", "rf": "Random Forest",
          "linearboost": "LinearBoost", "ensemble": "Ensemble (mean)",
          "logreg": "Logistic Regression (baseline)"}
BASE = ["xgboost", "adaboost", "rf", "linearboost"]
FOCUS = "xgboost"  # the recommended model
N_BOOT, SEED = 2000, 0

# attribute: (group labels from the features, reference group)
ATTRIBUTES = {
    "Gender": (lambda d: d["Gender"].map({0: "Female", 1: "Male"}), "Female"),
    "Age at enrolment": (lambda d: pd.cut(d["Age at enrollment"], [0, 20, 25, 200],
                                          labels=["17-20", "21-25", "26+"]).astype(str), "17-20"),
    "Scholarship holder": (lambda d: d["Scholarship holder"].map({0: "No", 1: "Yes"}), "No"),
    "Debtor": (lambda d: d["Debtor"].map({0: "No", 1: "Yes"}), "No"),
    "Displaced": (lambda d: d["Displaced"].map({0: "No", 1: "Yes"}), "No"),
}


def rates(y, yhat):
    """y, yhat: boolean arrays, True = Dropout."""
    tp = int((y & yhat).sum()); fn = int((y & ~yhat).sum())
    fp = int((~y & yhat).sum()); tn = int((~y & ~yhat).sum())
    div = lambda a, b: a / b if b else np.nan
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "n": len(y), "n_dropout": tp + fn, "base_rate": div(tp + fn, len(y)),
        "flag_rate": div(tp + fp, len(y)), "recall": rec, "fpr": div(fp, fp + tn),
        "fnr": div(fn, tp + fn), "precision": prec,
        "f1": div(2 * prec * rec, prec + rec) if tp else 0.0,
        "accuracy": div(tp + tn, len(y)), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }


def boot_gap(y, yhat, g, a, b, metric, rng):
    """95% bootstrap interval of metric(a) - metric(b), resampling within each group."""
    ia, ib = np.flatnonzero(g == a), np.flatnonzero(g == b)
    out = []
    for _ in range(N_BOOT):
        sa, sb = rng.choice(ia, len(ia)), rng.choice(ib, len(ib))
        out.append(rates(y[sa], yhat[sa])[metric] - rates(y[sb], yhat[sb])[metric])
    return np.nanpercentile(out, [2.5, 97.5])


def load():
    preds = pd.read_csv(os.path.join(RESULTS_PATH, "test_predictions.csv"))
    feats = load_stage_df(3).drop(columns=["Target"])  # stage 3 has every column
    return preds.join(feats, on="row")


def fmt(x, pct=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


# ---------------------------------------------------------------- bias audit
def bias_audit(df):
    rng = np.random.default_rng(SEED)
    rows, md = [], ["# Bias audit (test set, 726 students per stage)", "",
                    "Rates are in %. A student is flagged when the risk score is >= 0.5. The gaps "
                    "compare each group with the reference group (ref); brackets are 95% bootstrap "
                    "intervals, shown for XGBoost and the ensemble. If an interval contains 0, the "
                    "gap could be noise.", ""]
    for stage in (1, 2, 3):
        s = df[df.stage == stage]
        y = (s.y_true == POS_LABEL).to_numpy()
        md += [f"## Stage {stage}: {STAGE_NAMES[stage]}", ""]
        for attr, (fn, ref) in ATTRIBUTES.items():
            g = fn(s).to_numpy()
            groups = [ref] + sorted(set(g) - {ref})
            md += [f"### {attr}", "",
                   "| Model | Group | n | Dropout rate | Flag rate | Recall | FPR | Precision | F1 "
                   "| Recall gap | FPR gap |",
                   "|---|---|---|---|---|---|---|---|---|---|---|"]
            for m in MODELS:
                yhat = (s[f"p_{m}"] >= 0.5).to_numpy()
                for grp in groups:
                    mask = g == grp
                    r = rates(y[mask], yhat[mask])
                    gap_r = gap_f = "ref"
                    rec = {"stage": stage, "model": m, "attribute": attr, "group": grp, **r}
                    if grp != ref:
                        rr = rates(y[g == ref], yhat[g == ref])
                        if m in (FOCUS, "ensemble"):
                            ci_r = boot_gap(y, yhat, g, grp, ref, "recall", rng)
                            ci_f = boot_gap(y, yhat, g, grp, ref, "fpr", rng)
                            gap_r = f"{100*(r['recall']-rr['recall']):+.1f} [{100*ci_r[0]:+.1f}, {100*ci_r[1]:+.1f}]"
                            gap_f = f"{100*(r['fpr']-rr['fpr']):+.1f} [{100*ci_f[0]:+.1f}, {100*ci_f[1]:+.1f}]"
                            rec.update(recall_gap_lo=ci_r[0], recall_gap_hi=ci_r[1],
                                       fpr_gap_lo=ci_f[0], fpr_gap_hi=ci_f[1])
                        else:
                            gap_r = f"{100*(r['recall']-rr['recall']):+.1f}"
                            gap_f = f"{100*(r['fpr']-rr['fpr']):+.1f}"
                        rec.update(recall_gap=r["recall"] - rr["recall"], fpr_gap=r["fpr"] - rr["fpr"])
                    rows.append(rec)
                    md.append(f"| {MODELS[m] if grp == ref else ''} | {grp} | {r['n']} | "
                              f"{fmt(r['base_rate'])} | {fmt(r['flag_rate'])} | {fmt(r['recall'])} | "
                              f"{fmt(r['fpr'])} | {fmt(r['precision'])} | {fmt(r['f1'], False)} | "
                              f"{gap_r} | {gap_f} |")
            md.append("")
    return pd.DataFrame(rows), md


# ---------------------------------------------------------------- failure cases
KEY = ["Age at enrollment", "Admission grade", "Scholarship holder", "Debtor",
       "Tuition fees up to date", "Gender", "Displaced",
       "Curricular units 1st sem (enrolled)", "Curricular units 1st sem (approved)",
       "Curricular units 1st sem (grade)", "Curricular units 2nd sem (evaluations)",
       "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)"]
SHORT = {"Age at enrollment": "Age", "Admission grade": "Adm. grade", "Scholarship holder": "Scholarship",
         "Tuition fees up to date": "Fees up to date", "Curricular units 1st sem (enrolled)": "S1 enrolled",
         "Curricular units 1st sem (approved)": "S1 approved", "Curricular units 1st sem (grade)": "S1 grade",
         "Curricular units 2nd sem (evaluations)": "S2 evals", "Curricular units 2nd sem (approved)": "S2 approved",
         "Curricular units 2nd sem (grade)": "S2 grade", "Gender": "Male"}


def outcome(s, m=FOCUS):
    y, yhat = s.y_true == POS_LABEL, s[f"p_{m}"] >= 0.5
    return np.select([y & yhat, y & ~yhat, ~y & yhat], ["TP", "FN", "FP"], "TN")


def failure_cases(df):
    md = ["# Failure cases: XGBoost, test set", "",
          "FN = dropout the model missed, FP = graduate it flagged. The same 726 students are in "
          "the test set at every stage, so each one can be followed across stages.", ""]
    df = df.copy()
    df["outcome"] = outcome(df)
    df["n_models_wrong"] = sum((df[f"p_{m}"] >= 0.5) != (df.y_true == POS_LABEL) for m in BASE)

    md += ["## 1. Errors, confidence and agreement between models", "",
           "| Stage | FN | FP | Confident FN (risk < 0.2) | Confident FP (risk > 0.8) "
           "| Errors all 4 models make | Errors only XGBoost makes |", "|---|---|---|---|---|---|---|"]
    for st in (1, 2, 3):
        s = df[df.stage == st]
        err = s[s.outcome.isin(["FN", "FP"])]
        md.append(f"| {st} | {(s.outcome=='FN').sum()} | {(s.outcome=='FP').sum()} | "
                  f"{((s.outcome=='FN') & (s.p_xgboost < 0.2)).sum()} | "
                  f"{((s.outcome=='FP') & (s.p_xgboost > 0.8)).sum()} | "
                  f"{(err.n_models_wrong == 4).sum()} ({100*(err.n_models_wrong==4).mean():.0f}%) | "
                  f"{(err.n_models_wrong == 1).sum()} |")
    md.append("")

    w = df.pivot(index="row", columns="stage", values="outcome")
    md += ["## 2. What happens to stage-1 errors later", "",
           "| Stage-1 outcome | n | Fixed at stage 2 | Fixed at stage 3 | Still wrong at stage 3 |",
           "|---|---|---|---|---|"]
    for o, ok in (("FN", "TP"), ("FP", "TN")):
        sub = w[w[1] == o]
        md.append(f"| {o} | {len(sub)} | {(sub[2]==ok).sum()} | {(sub[3]==ok).sum()} | "
                  f"{(sub[3]==o).sum()} |")
    new = {st: ((w[st].isin(['FN', 'FP'])) & (w[st - 1].isin(['TP', 'TN']))).sum() for st in (2, 3)}
    md += ["", f"New errors (correct at the previous stage, wrong now): stage 2: {new[2]}, "
               f"stage 3: {new[3]}.", ""]

    md += ["## 3. Mean feature values by outcome", "",
           "Binary features are shown as % of students. Semester features are shown at every stage "
           "for comparison, but the stage-1 model does not see them.", ""]
    for st in (1, 2, 3):
        s = df[df.stage == st]
        md += [f"### Stage {st}: {STAGE_NAMES[st]}", "",
               "| Outcome | n | " + " | ".join(SHORT.get(k, k) for k in KEY) + " |",
               "|---|---|" + "---|" * len(KEY)]
        for o in ("TP", "FN", "FP", "TN"):
            g = s[s.outcome == o]
            vals = [f"{100*g[k].mean():.0f}%" if s[k].isin([0, 1]).all() else f"{g[k].mean():.1f}"
                    for k in KEY]
            md.append(f"| {o} | {len(g)} | " + " | ".join(vals) + " |")
        md.append("")

    s3 = df[df.stage == 3]
    drop = s3[s3.y_true == POS_LABEL]
    no_eval = drop["Curricular units 2nd sem (evaluations)"] == 0
    passed = drop["Curricular units 2nd sem (approved)"] > 0
    md += ["## 4. Stage 3: does the model only catch students who already left?", "",
           "| Dropouts | With 0 S2 evaluations | Caught | With >= 1 S2 evaluation | Caught |",
           "|---|---|---|---|---|",
           f"| {len(drop)} | {no_eval.sum()} | {(drop[no_eval].outcome=='TP').mean()*100:.1f}% | "
           f"{(~no_eval).sum()} | {(drop[~no_eval].outcome=='TP').mean()*100:.1f}% |", "",
           f"Dropouts who passed at least one 2nd-semester unit: {passed.sum()}, of whom "
           f"{(drop[passed].outcome=='TP').mean()*100:.1f}% are caught.", ""]

    md += ["## 5. Most confident errors at stage 2", ""]
    s2 = df[df.stage == 2]
    cols = ["row", "p_xgboost", "n_models_wrong"] + KEY[:10]
    for o, asc, title in (("FN", True, "Missed dropouts with the lowest risk"),
                          ("FP", False, "Graduates with the highest risk")):
        ex = s2[s2.outcome == o].sort_values("p_xgboost", ascending=asc).head(5)[cols]
        md += [f"**{title}**", "", "| " + " | ".join(SHORT.get(c, c) for c in cols) + " |",
               "|" + "---|" * len(cols)]
        for _, r in ex.iterrows():
            md.append("| " + " | ".join(f"{r[c]:.2f}" if c == "p_xgboost" else
                                        (f"{r[c]:.1f}" if isinstance(r[c], float) and r[c] % 1 else f"{int(r[c])}")
                                        for c in cols) + " |")
        md.append("")
    return md


def main():
    df = load()
    table, md_bias = bias_audit(df)
    table.to_csv(os.path.join(RESULTS_PATH, "fairness.csv"), index=False)
    with open(os.path.join(RESULTS_PATH, "fairness.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_bias) + "\n")
    with open(os.path.join(RESULTS_PATH, "failure_cases.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(failure_cases(df)) + "\n")
    print("Wrote results/fairness.csv, results/fairness.md and results/failure_cases.md")


if __name__ == "__main__":
    main()
