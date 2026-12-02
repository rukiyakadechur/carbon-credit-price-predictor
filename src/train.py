"""Train, compare, and save the best price model."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import CATEGORICAL, DATA_PATH, METRICS_PATH, MODEL_PATH, TARGET


def build_pipeline(regressor):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("vol", Pipeline([("log", FunctionTransformer(np.log1p)),
                          ("sc", StandardScaler())]), ["volume_tonnes"]),
        ("num", StandardScaler(), ["vintage_year", "cobenefit_score", "ccp_label"]),
    ])
    return TransformedTargetRegressor(
        regressor=Pipeline([("pre", pre), ("model", regressor)]),
        func=np.log1p, inverse_func=np.expm1,
    )


def evaluate(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_%": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }


def main():
    df = pd.read_csv(DATA_PATH)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "Ridge (baseline)": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            learning_rate=0.08, max_iter=400, random_state=42),
    }

    results, fitted = {}, {}
    for name, reg in candidates.items():
        pipe = build_pipeline(reg).fit(X_tr, y_tr)
        results[name] = evaluate(y_te, pipe.predict(X_te))
        fitted[name] = pipe
        print(name, results[name])

    best = min(results, key=lambda k: results[k]["MAPE_%"])
    best_pipe = fitted[best]

    ratio = (y_te / best_pipe.predict(X_te)).to_numpy()
    q10, q90 = np.quantile(ratio, [0.10, 0.90])

    Path(MODEL_PATH).parent.mkdir(exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump({"best_model": best, "results": results,
                   "ratio_p10": float(q10), "ratio_p90": float(q90)}, f, indent=2)
    print(f"\nBest model: {best} -> saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()