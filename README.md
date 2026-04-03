# Custom Linear Regression

Implemented linear regressions from scratch using NumPy. Without sklearn for the models themselves.

## What's Implemented

### Linear Regression
- **AnalyticalLinearRegression** — analytical solution (OLS)
- **OwnSGDRegressor** — stochastic gradient descent
- **GradientDescent** — regular gradient descent

### Regularization
- **Ridge** — L2 regularization
- **LassoCD** — L1 regularization (coordinate descent)
- **ElasticNetCD** — Elastic Net (L1 + L2)

### Scalers
- **MinMaxScaler** — normalization to [0, 1]
- **StandardScaler** — standardization (mean=0, std=1)

### Feature Pipeline
Created a pipeline for feature generation from text data:
- `RemoveSpareChars` — remove special characters
- `AddTopNFeatures` — create binary features from top-N values
- `ClipEmissions` — clip outliers
- `CleanEmissions` — remove outliers


## Comparison with sklearn

Tested all models on the Two Sigma Connect dataset (49K apartments in NYC):

| Model | RMSE test | R² test |
|--------|-----------|---------|
| own_analytical | 2115.82 | 0.373 |
| sk_analytical | 2115.82 | 0.373 |
| own_ridge | 2115.83 | 0.373 |
| sk_ridge | 2115.83 | 0.373 |
| own_lasso | 2115.84 | 0.373 |
| sk_lasso | 2116.04 | 0.373 |

Results are nearly identical to sklearn. For scalers, the difference is < 1e-14.

## Example

```python
from src.regressors import OwnSGDRegressor, Ridge, LassoCD
from src.scalers import StandardScaler
from src.preprocessing import RemoveSpareChars, AddTopNFeatures
from sklearn.pipeline import Pipeline

# Pipeline for features generate from most common tags
creating_features = Pipeline([
    ('feature_clean', RemoveSpareChars()),
    ('get_top_n_features', AddTopNFeatures())
])

# Model
model = OwnSGDRegressor(max_generations=1000, alpha=0.001)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

## Structure

```
src/
├── regressors.py         # all regression models
├── scalers.py           # MinMaxScaler, StandardScaler  
├── preprocessing.py     # pipeline transformations
└── utils.py             # metrics, gradients
data/                    # Two Sigma Connect dataset
main.ipynb              # experiments
```