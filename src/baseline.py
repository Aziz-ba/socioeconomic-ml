"""A runnable baseline model for the socio-economic score (regression).

Loads the bundled learning set, encodes the categorical features, trains a
Random Forest regressor and reports R² / MAE / RMSE + top features.
A DummyRegressor (mean strategy) is trained on the same split to provide a
meaningful reference: any ML model should beat it.

    python src/baseline.py
"""
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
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


def save_feature_chart(importances: pd.Series, out_path: pathlib.Path, top_n: int = 10):
    """Save a horizontal bar chart of the top-N feature importances to out_path."""
    top = importances.head(top_n).iloc[::-1]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top.values, color="#4C72B0")
    ax.set_xlabel("Feature importance")
    ax.set_title(f"Top {top_n} features driving the socio-economic score")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


X, y = prepare_data(df)

print(f"Rows: {len(df):,} | features after encoding: {X.shape[1]}")
print(f"Target: continuous socio-economic score (mean {y.mean():.1f}, std {y.std():.1f})")

# --- Quick 80/20 split: Dummy vs simple RF ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

dummy = DummyRegressor(strategy="mean")
dummy.fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)
dummy_mae = mean_absolute_error(y_test, dummy_pred)
dummy_rmse = np.sqrt(mean_squared_error(y_test, dummy_pred))

rf = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
mae_reduction = (dummy_mae - rf_mae) / dummy_mae * 100

print()
print(f"{'Metric':<8}  {'Mean baseline':>14}  {'Random Forest':>14}")
print(f"{'R²':<8}  {r2_score(y_test, dummy_pred):>14.3f}  {r2_score(y_test, rf_pred):>14.3f}")
print(f"{'MAE':<8}  {dummy_mae:>14.3f}  {rf_mae:>14.3f}")
print(f"{'RMSE':<8}  {dummy_rmse:>14.3f}  {rf_rmse:>14.3f}")
print(f"\nMAE reduction vs mean baseline: {mae_reduction:.1f}%")

# --- GridSearchCV for best hyperparameters ---
y_binned = pd.qcut(y, q=10, labels=False)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [10, 20, None],
}

print("\nRunning GridSearchCV for RandomForestRegressor...")
grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=skf.split(X, y_binned),
    scoring="r2",
    n_jobs=-1,
)
grid_search.fit(X, y)

print(f"\nBest Hyperparameters: {grid_search.best_params_}")
print(f"Best CV R² Score: {grid_search.best_score_:.3f}")

results = pd.DataFrame(grid_search.cv_results_)
summary = results[["param_n_estimators", "param_max_depth", "mean_test_score", "std_test_score"]]
print("\nGrid Search Results Summary:")
print(summary.to_string(index=False))

best_model = grid_search.best_estimator_
imp = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 10 features driving the score:")
print(imp.head(10).round(3).to_string())

chart_path = ROOT / "outputs" / "feature_importance.png"
save_feature_chart(imp, chart_path)
print(f"\nSaved feature importance chart to {chart_path.relative_to(ROOT)}")
