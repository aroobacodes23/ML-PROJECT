# Assignment 4 / Project Part 4 — Neural Network, Unsupervised Learning & Interpretability

**Notebook:** `Part4_NeuralNet_Unsupervised_Interpretability.ipynb` (executed, outputs included)
**Dataset:** `../Assignment-1/customer_churn_1000.csv` (same data, same 80/20 stratified split, same Part 1 pipeline, same 15 CV folds as Parts 2–3)

## What was done
| Brief requirement | Section | Summary |
|---|---|---|
| MLP in Keras with regularization | 4.1 | 15 → 64 → 32 → 1 ReLU/sigmoid network; dropout, L2 weight decay and early stopping compared on 7 configurations by 5-fold CV (training set only); selected network re-evaluated on the shared 15 folds; test set used once; 5-seed stability check |
| Clustering and/or PCA with interpretation | 4.2 | PCA (scree, loadings, 2-D projection), k-means (elbow, silhouette, profiles), Ward hierarchical (dendrogram), bootstrap stability |
| Compare with the best Part 3 model | 4.3 | Paired CV comparison vs. Part 3 XGBoost and Part 2 tree, test-set table, ROC/confusion matrices, paired bootstrap |
| Interpretability and fairness discussion | 4.4 – 4.6 | SHAP, permutation importance, partial dependence; group-wise audit by Gender and Age; refit without sensitive attributes; proxy checks; written discussion and responsible-use statement |

## Headline results
| Model | CV F1 (15 folds) | CV ROC-AUC | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| Decision tree (Part 2) | 0.942 | 0.948 | 0.973 | 0.984 |
| **XGBoost (Part 3 best)** | **0.973** | **0.996** | **0.995** | **1.000** |
| MLP (Keras, L2 weight decay) | 0.875 | 0.952 | 0.881 | 0.965 |
| MLP (no regularization) | 0.860 | 0.947 | 0.874 | 0.953 |

* The MLP does **not** beat the Part 3 XGBoost (worse in 15/15 folds); wider/deeper networks did not close the gap. The churn signal is step-shaped (thresholds near 15 days of payment delay and 5 support calls), which trees represent natively.
* PCA/clustering: PC1 is a "service-friction" axis (Support Calls, Payment Delay, Tenure) that separates churners (AUC 0.86) without using the label; clusters are weak (silhouette ≈ 0.09) and algorithm-dependent, so they are treated as a risk segmentation rather than customer types.
* Fairness: Gender and Age are used by the models; removing them costs about 0.08 F1, and removing them trades a selection-rate gap for an error-rate gap. See Section 4.5–4.6 for the full discussion.

## Running it
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy xgboost shap tensorflow
jupyter notebook Part4_NeuralNet_Unsupervised_Interpretability.ipynb
```
Full run time is roughly 13–15 minutes on one CPU core (the Keras cross-validation dominates).
*Note:* TensorFlow may not yet provide wheels for the newest Python releases (your `.venv` uses Python 3.14); if `pip install tensorflow` fails, create the environment with Python 3.12 or 3.13.
