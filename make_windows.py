"""Prepare matched forecast origins for four lookbacks and four horizons. No imputation."""
from pathlib import Path
import pandas as pd

out = Path("data/windows")
out.mkdir(exist_ok=True)
summary = []
for i in range(1, 5):
    run = f"T{i}"
    s = pd.read_csv(f"data/{run}_10min.csv", index_col="end", parse_dates=True).hum_upper
    assert s.index.equals(pd.date_range(s.index.min(), periods=len(s), freq="10min"))
    # The first observation at 00:10 covers (00:00, 00:10].
    for start in pd.date_range(s.index.min().normalize(), s.index.max().normalize()):
        y = s.loc[(s.index > start) & (s.index <= start + pd.Timedelta(days=8))]
        if len(y) == 1152 and y.notna().all():
            break
    else:
        raise ValueError(f"No complete 8-day window for {run}")
    steps = (1, 3, 6, 12)
    x = pd.DataFrame({f"rh_lag{k}": y.shift(k) for k in range(max(steps))})
    for h in steps:
        x[f"target_time_{h}"] = y.index + pd.Timedelta(minutes=10*h)
        x[f"target_rh_{h}"] = y.shift(-h)
    for split, lo, hi, count in [("train",0,576,553),("cal",576,864,276),("test",864,1152,276)]:
        # Match origins across all horizons without crossing split boundaries.
        a = x.iloc[max(lo,max(steps)-1):hi-max(steps)]
        assert len(a)==count and not a.isna().any().any()
        for h in steps:
            times = a[f"target_time_{h}"]
            assert times.max() <= y.index[hi-1]
            assert (times - a.index == pd.Timedelta(minutes=10*h)).all()
            assert (a[f"target_rh_{h}"].to_numpy()==s.loc[times].to_numpy()).all()
        a.to_csv(out/f"{run}_{split}.csv",index_label="origin")
        summary.append(dict(run=run,start=start.date(),split=split,samples=len(a),
                            first_origin=a.index[0],last_origin=a.index[-1],
                            last_target=a.target_time_12.max()))
pd.DataFrame(summary).to_csv("reports/windows.csv",index=False)
