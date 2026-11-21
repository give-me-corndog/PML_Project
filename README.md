Project notebook is messy rn, will split into proper py files

data.csv is the raw downloaded data

for_n_sem.csv is the data after dropping some columns

the joblib files are the adaboost models

Link to Report: https://docs.google.com/document/d/1OSLztC1X4JzbGTAP5s8H_3Ub6iCMYvPV1CBF74pECO0/edit?usp=sharing

## XGBoost (from scratch)

`xgboost_scratch_mod.py` implements XGBoost from scratch, with binary logistic loss and histogram-based split finding. It trains one model per processed dataset, using the same train/test split (`test_size=0.2, random_state=67`, stratified), 5-fold CV (`seed=420`) and F1-on-Dropout metric as the AdaBoost and Random Forest notebooks. The scores are therefore directly comparable.

- Train (~15 min): `python xgboost_scratch_mod.py`. The models are saved to `Models/XGBoost_Models/`.
- Load a saved model (the classes must be imported first):
  ```python
  import joblib
  from xgboost_scratch_mod import MyXGBoostClassifier, XGBRegressionTree, XGBTreeNode
  model = joblib.load("Models/XGBoost_Models/xgboost_3rdsem.joblib")
  ```

| Model | Best config | CV F1 | Test F1 (Dropout) | Test Accuracy |
|---|---|---|---|---|
| 3rd sem onwards | 200 trees, depth 3, lr 0.1, λ=5 | 0.880 | 0.888 | 0.916 |
| 2nd sem | 100 trees, depth 2, lr 0.3, λ=1 | 0.854 | 0.850 | 0.888 |
| 1st sem | 200 trees, depth 3, lr 0.1, λ=1 | 0.703 | 0.717 | 0.791 |
