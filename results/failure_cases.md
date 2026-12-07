# Failure cases: XGBoost, test set

FN = dropout the model missed, FP = graduate it flagged. The same 726 students are in the test set at every stage, so each one can be followed across stages.

## 1. Errors, confidence and agreement between models

| Stage | FN | FP | Confident FN (risk < 0.2) | Confident FP (risk > 0.8) | Errors all 4 models make | Errors only XGBoost makes |
|---|---|---|---|---|---|---|
| 1 | 91 | 61 | 24 | 6 | 83 (55%) | 9 |
| 2 | 54 | 27 | 24 | 5 | 40 (49%) | 3 |
| 3 | 42 | 19 | 26 | 3 | 34 (56%) | 3 |

## 2. What happens to stage-1 errors later

| Stage-1 outcome | n | Fixed at stage 2 | Fixed at stage 3 | Still wrong at stage 3 |
|---|---|---|---|---|
| FN | 91 | 52 | 62 | 29 |
| FP | 61 | 45 | 52 | 9 |

New errors (correct at the previous stage, wrong now): stage 2: 26, stage 3: 14.

## 3. Mean feature values by outcome

Binary features are shown as % of students. Semester features are shown at every stage for comparison, but the stage-1 model does not see them.

### Stage 1: At enrolment

| Outcome | n | Age | Adm. grade | Scholarship | Debtor | Fees up to date | Male | Displaced | S1 enrolled | S1 approved | S1 grade | S2 evals | S2 approved | S2 grade |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TP | 193 | 28.8 | 121.0 | 4% | 36% | 52% | 58% | 36% | 5.9 | 2.2 | 6.7 | 7.3 | 1.7 | 5.0 |
| FN | 91 | 24.7 | 128.7 | 18% | 5% | 100% | 34% | 57% | 5.9 | 3.1 | 8.1 | 7.2 | 2.2 | 6.7 |
| FP | 61 | 25.4 | 124.8 | 13% | 21% | 90% | 56% | 41% | 6.5 | 5.9 | 11.9 | 8.1 | 5.8 | 12.1 |
| TN | 381 | 21.0 | 129.8 | 44% | 3% | 100% | 21% | 60% | 6.8 | 6.4 | 12.9 | 8.3 | 6.3 | 12.9 |

### Stage 2: After 1st semester

| Outcome | n | Age | Adm. grade | Scholarship | Debtor | Fees up to date | Male | Displaced | S1 enrolled | S1 approved | S1 grade | S2 evals | S2 approved | S2 grade |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TP | 230 | 28.1 | 122.4 | 4% | 30% | 60% | 54% | 40% | 5.8 | 1.8 | 6.0 | 6.7 | 1.3 | 4.3 |
| FN | 54 | 24.8 | 128.0 | 26% | 9% | 98% | 35% | 56% | 6.5 | 5.7 | 12.2 | 9.5 | 4.2 | 10.9 |
| FP | 27 | 22.6 | 123.9 | 19% | 22% | 81% | 44% | 63% | 5.0 | 3.6 | 8.3 | 6.6 | 4.2 | 8.8 |
| TN | 415 | 21.6 | 129.5 | 41% | 5% | 100% | 24% | 57% | 6.8 | 6.5 | 13.0 | 8.4 | 6.4 | 13.0 |

### Stage 3: After 2nd semester

| Outcome | n | Age | Adm. grade | Scholarship | Debtor | Fees up to date | Male | Displaced | S1 enrolled | S1 approved | S1 grade | S2 evals | S2 approved | S2 grade |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TP | 242 | 28.2 | 122.6 | 6% | 31% | 62% | 53% | 40% | 5.8 | 2.0 | 6.4 | 7.0 | 1.3 | 4.5 |
| FN | 42 | 23.5 | 128.0 | 24% | 2% | 98% | 36% | 60% | 6.3 | 5.6 | 11.6 | 8.7 | 5.2 | 11.5 |
| FP | 19 | 22.9 | 123.8 | 16% | 16% | 84% | 47% | 53% | 4.4 | 3.4 | 7.9 | 6.0 | 2.9 | 7.4 |
| TN | 423 | 21.6 | 129.4 | 40% | 5% | 99% | 25% | 57% | 6.8 | 6.4 | 12.9 | 8.4 | 6.4 | 13.0 |

## 4. Stage 3: does the model only catch students who already left?

| Dropouts | With 0 S2 evaluations | Caught | With >= 1 S2 evaluation | Caught |
|---|---|---|---|---|
| 284 | 47 | 91.5% | 237 | 84.0% |

Dropouts who passed at least one 2nd-semester unit: 132, of whom 71.2% are caught.

## 5. Most confident errors at stage 2

**Missed dropouts with the lowest risk**

| row | p_xgboost | n_models_wrong | Age | Adm. grade | Scholarship | Debtor | Fees up to date | Male | Displaced | S1 enrolled | S1 approved | S1 grade |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 307 | 0.03 | 4 | 18 | 124.8 | 0 | 0 | 1 | 0 | 1 | 8 | 7 | 13.4 |
| 3555 | 0.03 | 4 | 19 | 135.8 | 1 | 0 | 1 | 0 | 1 | 6 | 6 | 12.7 |
| 2460 | 0.04 | 4 | 19 | 119 | 1 | 0 | 1 | 0 | 1 | 7 | 7 | 12.1 |
| 3183 | 0.04 | 4 | 19 | 131.4 | 0 | 0 | 1 | 0 | 0 | 7 | 7 | 13.4 |
| 90 | 0.04 | 4 | 18 | 131 | 0 | 0 | 1 | 0 | 1 | 7 | 6 | 12.5 |

**Graduates with the highest risk**

| row | p_xgboost | n_models_wrong | Age | Adm. grade | Scholarship | Debtor | Fees up to date | Male | Displaced | S1 enrolled | S1 approved | S1 grade |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2012 | 1.00 | 4 | 53 | 156.5 | 0 | 0 | 1 | 1 | 0 | 11 | 2 | 15 |
| 1392 | 0.98 | 4 | 21 | 111.9 | 0 | 0 | 1 | 1 | 1 | 5 | 0 | 0 |
| 1644 | 0.97 | 4 | 32 | 120.4 | 0 | 1 | 0 | 0 | 0 | 15 | 14 | 10.2 |
| 2637 | 0.87 | 4 | 20 | 122.1 | 0 | 0 | 1 | 1 | 1 | 5 | 3 | 10.7 |
| 1267 | 0.84 | 4 | 28 | 98.7 | 1 | 0 | 1 | 1 | 0 | 5 | 3 | 10 |

