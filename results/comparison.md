Baselines for comparison, not part of the ensemble: Logistic Regression (baseline).

### Stage 1: At enrolment

| Model | CV F1 (mean ± std) | Test F1 (Dropout) | Precision | Recall | Accuracy | ROC AUC |
|---|---|---|---|---|---|---|
| AdaBoost | 0.704 ± 0.019 | 0.707 | 0.732 | 0.683 | 0.778 | 0.864 |
| Random Forest | 0.676 ± 0.013 | 0.657 | 0.795 | 0.560 | 0.771 | 0.864 |
| XGBoost | 0.703 ± 0.021 | 0.717 | 0.760 | 0.680 | 0.791 | 0.873 |
| LinearBoost | 0.714 ± 0.019 | 0.717 | 0.726 | 0.708 | 0.781 | 0.827 |
| Ensemble (mean) | — | 0.713 | 0.746 | 0.683 | 0.785 | 0.875 |
| Logistic Regression (baseline) | 0.719 ± 0.021 | **0.721** | 0.697 | 0.746 | 0.774 | 0.868 |

### Stage 2: After 1st semester

| Model | CV F1 (mean ± std) | Test F1 (Dropout) | Precision | Recall | Accuracy | ROC AUC |
|---|---|---|---|---|---|---|
| AdaBoost | 0.851 ± 0.007 | 0.840 | 0.860 | 0.820 | 0.877 | 0.935 |
| Random Forest | 0.834 ± 0.016 | 0.839 | 0.909 | 0.778 | 0.883 | 0.942 |
| XGBoost | 0.854 ± 0.011 | 0.850 | 0.895 | 0.810 | 0.888 | 0.947 |
| LinearBoost | 0.817 ± 0.006 | 0.816 | 0.819 | 0.813 | 0.857 | 0.896 |
| Ensemble (mean) | — | 0.843 | 0.875 | 0.813 | 0.882 | 0.941 |
| Logistic Regression (baseline) | 0.858 ± 0.006 | **0.852** | 0.852 | 0.852 | 0.884 | 0.942 |

### Stage 3: After 2nd semester

| Model | CV F1 (mean ± std) | Test F1 (Dropout) | Precision | Recall | Accuracy | ROC AUC |
|---|---|---|---|---|---|---|
| AdaBoost | 0.870 ± 0.014 | 0.881 | 0.930 | 0.838 | 0.912 | 0.958 |
| Random Forest | 0.869 ± 0.011 | 0.880 | 0.944 | 0.824 | 0.912 | 0.957 |
| XGBoost | 0.880 ± 0.011 | **0.888** | 0.927 | 0.852 | 0.916 | 0.960 |
| LinearBoost | 0.847 ± 0.006 | 0.838 | 0.830 | 0.845 | 0.872 | 0.924 |
| Ensemble (mean) | — | 0.883 | 0.917 | 0.852 | 0.912 | 0.961 |
| Logistic Regression (baseline) | 0.877 ± 0.010 | 0.885 | 0.892 | 0.877 | 0.910 | 0.960 |
