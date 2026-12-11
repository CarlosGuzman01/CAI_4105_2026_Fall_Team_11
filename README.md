# CAI 4105 – Team 11

## Members

1. Abhiram Vedipala
2. Nicoll Verjan
3. Carlos Guzman

## Challenge 3 – Recommender System: Item Rating Prediction

**Notebook**: `3-challenge/final_notebook.ipynb` runs the full workflow, from loading the data to writing `predictions.csv`. `3-challenge/notebook.ipynb` is the earlier starter notebook. All models are implemented with NumPy inside the notebook, so no extra code files are needed.

**Files**: `predictions.csv` (ID and predicted rating for all 2,500 test rows), `data/` (provided CSVs), `environment.yml` (pinned environment).

**Environment**: from inside `3-challenge/`:

```
conda env create -f environment.yml
conda activate cai4105-team11-c3
python -m ipykernel install --user --name cai4105-team11-c3
jupyter lab final_notebook.ipynb
```

**Reproduce**: run the notebook top to bottom from inside `3-challenge/` (about 1 minute). The seed is fixed at 42, and re-running writes the same `predictions.csv`.

**Data**: 7,500 training ratings from 200 users on 200 items. The user–item matrix is 81.25% sparse. Ratings skew high (mean 3.92; 4s and 5s are 71% of ratings). Users have 13–80 ratings and items 23–67. Every test user and item appears in training.

**Validation**: 5-fold shuffled K-Fold over the training ratings (seed 42), with RMSE as the primary metric. In each fold the user–item matrix, biases, similarities and latent factors are built from the training fold only, so validation ratings never leak into the models. Unobserved cells stay missing rather than being treated as zero ratings. Train-fold RMSE is reported next to CV RMSE to diagnose overfitting. The test set is used only to write the predictions.

**Models evaluated** (5-fold CV RMSE, best configuration after tuning):

| Model | Tuned setting | Train RMSE | CV RMSE |
|---|---|---:|---:|
| **Matrix factorization (biased, SGD) – final** | 50 factors, reg 0.1 | 0.687 | **0.897** |
| Mean-based baseline (μ + b_u + b_i) | regularised biases | 0.856 | 0.898 |
| User-based CF (KNN on baseline residuals) | k = 40, cosine | 0.867 | 0.899 |
| Item-based CF (KNN on baseline residuals) | k = 40, cosine | 0.851 | 0.899 |
| Global mean (reference) | – | 0.999 | 0.999 |

KNN was tuned over k ∈ {10, 20, 40, 80} and similarity ∈ {cosine, Pearson-baseline with shrinkage}. Pearson-baseline overfit strongly (train RMSE about 0.53). MF was tuned over factors ∈ {5, 20, 50} and regularisation ∈ {0.05, 0.1}, and the stronger regularisation won at every size.

**Final model**: biased matrix factorization with 50 latent factors and regularisation 0.1, refit on all 7,500 training ratings. **CV RMSE 0.8974 (±0.018)**. It has the lowest validation RMSE, trains in seconds, and predicts any pair with a dot product. The margin over the bias baseline (about 0.001) is smaller than the fold-to-fold spread, so the baseline remains a strong, simpler fallback. Predictions are clipped to [1, 5] and not rounded.
