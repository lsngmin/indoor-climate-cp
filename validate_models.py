"""Compare fixed point forecasters using only the four training days."""
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

STEPS = (1, 3, 6, 12)


def svr_model():
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10, epsilon=0.1, gamma="scale"))


def validate():
    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "LightGBM": LGBMRegressor(
            n_estimators=80, learning_rate=0.05, num_leaves=7,
            min_child_samples=15, n_jobs=1, random_state=23, verbosity=-1,
        ),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=80, min_samples_leaf=3, random_state=23),
        "SVR": svr_model(),
        "KNN": KNeighborsRegressor(n_neighbors=10, weights="distance"),
    }
    rows = []
    for run in range(1, 5):
        df = pd.read_csv(f"data/windows/T{run}_train.csv", parse_dates=["origin", "target_time_12"])
        for day in (3, 4):
            cut = df.origin.min().normalize() + pd.Timedelta(days=day - 1)
            # Align all horizons and keep targets inside the corresponding day.
            train = df.target_time_12 <= cut
            val = (df.origin > cut) & (df.target_time_12 <= cut + pd.Timedelta(days=1))
            assert val.sum() == 132 and df.target_time_12[train].max() < df.origin[val].min()
            for lookback in STEPS:
                x = df[[f"rh_lag{i}" for i in range(lookback)]]
                for horizon in STEPS:
                    y = df[f"target_rh_{horizon}"]
                    for name, model in models.items():
                        pred = model.fit(x[train], y[train]).predict(x[val])
                        error = pred - y[val].to_numpy()
                        rows.append((run, day, lookback, horizon, name,
                                     np.abs(error).mean(), np.square(error).mean()))
    return pd.DataFrame(rows, columns=["run", "day", "L", "h", "model", "mae", "mse"])


if __name__ == "__main__":
    results = validate()
    results.to_csv(Path("data") / "validation.csv", index=False)
    scores = results.groupby("model")[["mae", "mse"]].mean()
    by_condition = results.groupby(["run", "L", "h", "model"]).mae.mean().unstack()
    assert by_condition.shape == (64, 5) and not by_condition.isna().any().any()
    scores["rmse"] = np.sqrt(scores.pop("mse"))
    scores["wins"] = by_condition.eq(by_condition.min(axis=1), axis=0).sum()
    print(scores.sort_values("mae").round(4))
    print(results.pivot_table(index="h", columns="model", values="mae").round(4))
