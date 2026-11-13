"""A runnable baseline model for the socio-economic score (regression).

Loads the bundled learning set, encodes the categorical features, trains a
Random Forest regressor and reports R² / MAE / RMSE + top features.

    python src/baseline.py
"""
import pathlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

ROOT = pathlib.Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "learn_dataset.csv")

def prepare_data(df: pd.DataFrame):
    """Extract features and target, removing non-predictive identifiers.

    Drops UNIQUE_ID (record key) and insee_code (geographic commune code)
    before one-hot encoding categorical predictors. The drop_first=True
    argument is used to avoid the dummy variable trap by removing the first
    category of each feature, reducing redundancy.
    """
    target = "target"
    drop_cols = ["UNIQUE_ID", "insee_code"]
    X = pd.get_dummies(df.drop(columns=[target] + drop_cols), drop_first=True)
    y = df[target]
    return X, y


X, y = prepare_data(df)

y_binned = pd.qcut(y, q=10, labels=False)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

r2_scores, mae_scores, rmse_scores = [], [], []
feature_importances = np.zeros(X.shape[1])

for train_idx, test_idx in skf.split(X, y_binned):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    r2_scores.append(r2_score(y_test, pred))
    mae_scores.append(mean_absolute_error(y_test, pred))
    rmse_scores.append(np.sqrt(mean_squared_error(y_test, pred)))
    feature_importances += model.feature_importances_ / skf.n_splits

print(f"Rows: {len(df):,} | features after encoding: {X.shape[1]}")
print(f"Target: continuous socio-economic score (mean {y.mean():.1f}, std {y.std():.1f})")
print("5-Fold Stratified CV Results:")
print(f"R²:   {np.mean(r2_scores):.3f} ± {np.std(r2_scores):.3f}")
print(f"MAE:  {np.mean(mae_scores):.3f} ± {np.std(mae_scores):.3f}")
print(f"RMSE: {np.mean(rmse_scores):.3f} ± {np.std(rmse_scores):.3f}")

imp = pd.Series(feature_importances, index=X.columns).sort_values(ascending=False)
print("\nTop 10 features driving the score:")
print(imp.head(10).round(3).to_string())
