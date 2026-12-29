"""Fit 64 models on train only. A residual becomes available at target_time."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

STEPS = (1, 3, 6, 12)
KEY = ["run", "lookback", "horizon"]


def svr_model():
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10, epsilon=0.1, gamma="scale"))


def predict_run(run):
    times = ["origin"] + [f"target_time_{h}" for h in STEPS]
    train, cal, test = [
        pd.read_csv(f"data/windows/{run}_{part}.csv", parse_dates=times)
        for part in ("train", "cal", "test")
    ]
    assert [len(train), len(cal), len(test)] == [553, 276, 276]
    assert train.target_time_12.max() < cal.origin.min()
    assert cal.target_time_12.max() < test.origin.min()
    future = pd.concat([cal.assign(split="cal"), test.assign(split="test")], ignore_index=True)
    assert future.origin.is_monotonic_increasing and future.origin.is_unique
    for lookback in STEPS:
        features = [f"rh_lag{i}" for i in range(lookback)]
        for h in STEPS:
            model = svr_model().fit(train[features], train[f"target_rh_{h}"])
            prediction = model.predict(future[features])
            observed = future[f"target_rh_{h}"]
            target = future[f"target_time_{h}"]
            assert (target - future.origin == pd.Timedelta(minutes=10*h)).all()
            yield pd.DataFrame(dict(
                run=run, lookback=lookback, horizon=h, split=future.split,
                origin=future.origin, target_time=target, prediction=prediction,
                observed=observed, residual=observed-prediction,
            ))


def main():
    rows = pd.concat([frame for i in range(1, 5) for frame in predict_run(f"T{i}")],
                     ignore_index=True)
    assert not rows.duplicated(KEY + ["origin"]).any()
    assert np.isfinite(rows[["prediction", "observed", "residual"]]).all().all()
    groups = rows.groupby(KEY + ["split"])
    assert groups.ngroups == 128 and groups.size().eq(276).all()
    rows.to_csv("data/svr_residuals.csv", index=False)
    metrics = rows.assign(abs_error=rows.residual.abs(), squared_error=rows.residual**2)
    scores = metrics.groupby(KEY + ["split"]).agg(
        n=("residual", "size"), mae=("abs_error", "mean"),
        mse=("squared_error", "mean"), mean_residual=("residual", "mean"),
    )
    scores["rmse"] = np.sqrt(scores.pop("mse"))
    Path("results").mkdir(exist_ok=True)
    scores.to_csv("results/svr_metrics.csv", float_format="%.6f")
    # Descriptive evaluation only. Never use these thresholds to calibrate intervals.
    diagnostics = []
    for horizon, group in metrics[metrics.split == "test"].groupby("horizon"):
        err = group.residual
        absolute = group.abs_error
        cutoff = absolute.quantile(0.90)
        large = err[absolute >= cutoff]
        diagnostics.append(dict(
            horizon_minutes=horizon*10, n=len(err), mean_residual=err.mean(),
            median_abs_error=absolute.median(), p90_abs_error=cutoff,
            overprediction_pct=100*err.lt(0).mean(), large_n=len(large),
            large_overprediction_n=large.lt(0).sum(),
            large_overprediction_pct=100*large.lt(0).mean(),
        ))
    pd.DataFrame(diagnostics).to_csv("results/error_direction.csv", index=False, float_format="%.6f")
    print(len(rows), "predictions")
    print(metrics.groupby(["split", "horizon"]).agg(
        mae=("abs_error", "mean"), rmse=("squared_error", lambda v: np.sqrt(v.mean()))
    ).round(4))


if __name__ == "__main__":
    main()
