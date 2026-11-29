"""What-if engine: try one actionable change at a time and report the ones that lower P(Dropout).

    whatif(stage, model, features, top_k=3) -> [{"change", "p_before", "p_after", "flips"}, ...]

The changes tried are: tuition fees up to date, a scholarship, clearing debt, and +1 / +2
approved curricular units in each semester the stage has data for (capped at units enrolled).
"""
from functools import lru_cache

from src.loading import POS_LABEL, load_split
from src.predict import label_for, p_dropout_batch, public_features, to_matrix

SEMESTERS = ("1st", "2nd")


@lru_cache(maxsize=None)
def _typical_grade(stage, sem):
    """Median training grade among students who passed at least one unit that semester."""
    X_train = load_split(stage)[0]
    passed = X_train[f"Curricular units {sem} sem (approved)"] > 0
    return float(X_train.loc[passed, f"Curricular units {sem} sem (grade)"].median())


def candidate_changes(stage, features):
    names = set(public_features(stage))
    cands = []

    def flag(feature, target, text):
        if feature in names and float(features[feature]) != target:
            cands.append((text, {**features, feature: target}))

    flag("Tuition fees up to date", 1, "Bring tuition fees up to date")
    flag("Scholarship holder", 1, "Award a scholarship")
    flag("Debtor", 0, "Clear outstanding debt")

    for sem in SEMESTERS:
        approved = f"Curricular units {sem} sem (approved)"
        enrolled = f"Curricular units {sem} sem (enrolled)"
        grade = f"Curricular units {sem} sem (grade)"
        if approved not in names:
            continue
        for k in (1, 2):
            new = min(float(features[approved]) + k, float(features[enrolled]))
            if new <= float(features[approved]):
                continue
            changed = {**features, approved: new}
            if float(features[grade]) == 0:  # passing units implies a non-zero average grade
                changed[grade] = _typical_grade(stage, sem)
            n = int(new - float(features[approved]))
            cands.append((f"Pass {n} more {sem}-semester unit{'s' if n > 1 else ''}", changed))
    return cands


def whatif(stage, model, features, top_k=3):
    cands = candidate_changes(stage, features)
    rows = [features] + [c for _, c in cands]
    p = p_dropout_batch(stage, model, to_matrix(stage, rows))
    p_before = float(p[0])
    before_label = label_for(p_before)

    results = [
        {
            "change": text,
            "p_before": p_before,
            "p_after": float(p_after),
            "flips": before_label == POS_LABEL and label_for(p_after) != POS_LABEL,
        }
        for (text, _), p_after in zip(cands, p[1:])
        if p_after < p_before
    ]
    results.sort(key=lambda r: r["p_after"])
    return results[:top_k]
