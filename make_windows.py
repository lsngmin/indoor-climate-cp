"""Prepare matched forecast origins for three history lengths. No imputation."""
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
    x = pd.DataFrame({f"rh_lag{k}": y.shift(k) for k in range(12)})
    x["target_time"] = y.index + pd.Timedelta(minutes=30)
    x["target_rh"] = y.shift(-3)
    for split, lo, hi, count in [("train",0,576,562),("cal",576,864,285),("test",864,1152,285)]:
        # Past inputs may precede the split. Labels must stay inside it.
        a = x.iloc[max(lo,11):hi-3]
        assert len(a)==count and not a.isna().any().any()
        assert a.target_time.max() == y.index[hi-1]
        a.to_csv(out/f"{run}_{split}.csv",index_label="origin")
        summary.append(dict(run=run,start=start.date(),split=split,samples=len(a),
                            first_origin=a.index[0],last_origin=a.index[-1],
                            last_target=a.target_time.max()))
pd.DataFrame(summary).to_csv("reports/windows.csv",index=False)
