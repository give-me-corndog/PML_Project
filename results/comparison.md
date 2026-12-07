Baselines for comparison, not part of the ensemble: Logistic Regression (baseline).

### Stage 1: At enrolment

| Model | CV F1 (mean ± std) | Test F1 (Dropout) | Precision | Recall | Accuracy | ROC AUC |
|---|---|---|---|---|---|---|
| AdaBoost | 0.690 ± 0.029 | 0.698 | 0.752 | 0.651 | 0.780 | 0.861 |
| Random Forest | 0.676 ± 0.013 | 0.657 | 0.795 | 0.560 | 0.771 | 0.864 |
| XGBoost | 0.703 ± 0.021 | 0.717 | 0.760 | 0.680 | 0.791 | 0.873 |
| LinearBoost | 0.714 ± 0.019 | 0.717 | 0.726 | 0.708 | 0.781 | 0.827 |
| Ensemble (mean) | — | 0.711 | 0.745 | 0.680 | 0.784 | 0.874 |
| Logistic Regression (baseline) | 0.719 ± 0.021 | **0.721** | 0.697 | 0.746 | 0.774 | 0.868 |

### Stage 2: After 1st semester

| Model | CV F1 (mean ± std) | Test F1 (Dropout) | Precision | Recall | Accuracy | ROC AUC |
|---|---|---|---|---|---|---|
| AdaBoost | 0.839 ± 0.008 | **0.860** | 0.891 | 0.831 | 0.894 | 0.936 |
| Random Forest | 0.834 ± 0.016 | 0.839 | 0.909 | 0.778 | 0.883 | 0.942 |
| XGBoost | 0.854 ± 0.011 | 0.850 | 0.895 | 0.810 | 0.888 | 0.947 |
| LinearBoost | 0.817 ± 0.006 | 0.816 | 0.819 | 0.813 | 0.857 | 0.896 |
| Ensemble (mean) | — | 0.842 | 0.872 | 0.813 | 0.880 | 0.942 |
| Logistic Regression (baseline) | 0.858 ± 0.006 | 0.852 | 0.852 | 0.852 | 0.884 | 0.942 |

### Stage 3: After 2nd semester

| Model | CV F1 (mean ± std) | Test F1 (Dropout) | Precision | Recall | Accuracy | ROC AUC |
|---|---|---|---|---|---|---|
| AdaBoost | 0.866 ± 0.012 | 0.888 | 0.931 | 0.849 | 0.916 | 0.956 |
| Random Forest | 0.869 ± 0.011 | 0.880 | 0.944 | 0.824 | 0.912 | 0.957 |
| XGBoost | 0.880 ± 0.011 | **0.888** | 0.927 | 0.852 | 0.916 | 0.960 |
| LinearBoost | 0.847 ± 0.006 | 0.838 | 0.830 | 0.845 | 0.872 | 0.924 |
| Ensemble (mean) | — | 0.883 | 0.920 | 0.849 | 0.912 | 0.961 |
| Logistic Regression (baseline) | 0.877 ± 0.010 | 0.885 | 0.892 | 0.877 | 0.910 | 0.960 |
