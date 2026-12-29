"""Audit Mendeley Data rmvgvkg8vn v1. All timestamps use the logger's clock."""
from pathlib import Path
from zipfile import ZipFile
from urllib.request import Request, urlopen
from shutil import copyfileobj
from collections import Counter
import pandas as pd

data = Path("data")
reports = Path("reports")
data.mkdir(exist_ok=True)
reports.mkdir(exist_ok=True)
archive = data / "rmvgvkg8vn_v1.zip"
if not archive.exists():
    url = "https://data.mendeley.com/public-api/zip/rmvgvkg8vn/download/1"
    tmp = archive.with_suffix(".part")
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r, tmp.open("wb") as f:
        copyfileobj(r, f)
    tmp.replace(archive)

prefix = "Datetime temp_LNS_1 temp_LNS_2 temp_LNS_3 temp_LNS_4 temp_sensor hum_sensor temp_outside hum_outside temp_upper hum_upper temp_intake hum_intake temp_outflow hum_outflow".split()
summary, daily, channels, inventory, gaps, hourly = [], [], [], [], [], []
with ZipFile(archive) as z:
    for run in ["T1", "T2", "T3", "T4"]:
        for kind, ext, target in [("low", ".txt", "hum_upper"), ("ref", ".csv", "RH[%]")]:
            parts = []
            for name in sorted(z.namelist()):
                if f"/{run} Data (" not in name or not name.endswith(ext):
                    continue
                path = data / "raw" / run / kind / Path(name).name
                path.parent.mkdir(parents=True, exist_ok=True)
                raw = z.read(name)
                path.write_bytes(raw)
                header, *rows = raw.splitlines()
                names = [x.strip().decode() for x in header.split(b",")]
                widths = Counter(s.count(b",")+1 for s in rows)
                if kind == "low":
                    assert names[:15] == prefix
                    allowed = {53}
                    if path.name in ("03.03.2022.txt", "03.04.2022.txt"):
                        allowed.update([49, 50])
                    a = pd.DataFrame([s.decode("ascii", "replace").split(",", 15)[:15]
                                      for s in rows if s.count(b",")+1 in allowed], columns=prefix)
                    t = pd.to_datetime(a.pop("Datetime").astype("string").str.strip(),
                                       format="%Y-%m-%d %H:%M:%S", errors="coerce")
                    t = t.where(t.dt.strftime("%m.%d.%Y") == path.stem)
                    a = a.iloc[:, 4:]
                else:
                    a = pd.DataFrame([s.decode("ascii", "replace").split(",")
                                      for s in rows if s.count(b",")==5], columns=names)
                    t = pd.to_datetime(a.pop("M_D_YYYY")+" "+a.pop("TIME[HH:mm:ss]"),
                                       format="%m/%d/%Y %H:%M:%S", errors="coerce")
                a.index = pd.DatetimeIndex(t, name="time")
                a = a.loc[a.index.notna()]
                inventory.append(dict(run=run, kind=kind, file=path.name, columns=len(names),
                                      rows=len(rows), parsed=len(a), widths=str(dict(widths))))
                if len(a):
                    parts.append(a)
            x = pd.concat(parts).sort_index(kind="stable").apply(pd.to_numeric, errors="coerce")
            dup = x.index.duplicated().sum()
            x = x[~x.index.duplicated()]
            for col, v in x.items():
                rh = col.startswith("hum") or col == "RH[%]"
                bad = v.notna() & ~v.between(0, 100) if rh else v.isna() & False
                channels.append(dict(run=run,kind=kind,channel=col,missing=v.isna().sum(),
                                     outside_RH_range=bad.sum(),zeros=v.eq(0).sum(),minimum=v.min(),
                                     median=v.median(),maximum=v.max()))
            s = x[target].where(x[target].between(0,100)).dropna()
            dt = s.index.to_series().diff().dt.total_seconds()
            for end, seconds in dt[dt > 60].items():
                gaps.append(dict(run=run,kind=kind,start=end-pd.Timedelta(seconds=seconds),
                                 end=end,seconds=int(seconds)))
            info = dict(run=run,kind=kind,first=s.index.min(),last=s.index.max(),
                        duplicates=dup,parsed_unique=len(x),RH_valid=len(s),median_sec=dt.median(),
                        gaps_gt60=len(dt[dt>60]),longest_sec=dt.max(),mean=s.mean(),
                        minimum=s.min(),maximum=s.max())
            if kind == "low":
                dates = sorted(pd.to_datetime(r["file"][:10],format="%m.%d.%Y") for r in inventory
                               if r["run"]==run and r["kind"]==kind)
                assert len(dates) == 35
                bins = s.resample("10min", closed="right", label="right")
                grid = pd.date_range(dates[0], periods=35*144, freq="10min")
                b = bins.mean().where(bins.count()>=30).reindex(grid + pd.Timedelta(minutes=10))
                b.to_csv(data/f"{run}_10min.csv", index_label="end")
                info["bins_10min"] = b.count()
                info["pairs_30min"] = b.rolling(4).count().eq(4).sum()
                delta = b.diff(3).abs().where(b.rolling(4).count().eq(4)).dropna()
                info["median_change_pp"] = delta.median()
                info["p95_change_pp"] = delta.quantile(.95)
                for hour, values in delta.groupby(delta.index.hour):
                    hourly.append(dict(run=run, end_hour=hour, pairs=len(values),
                                       change_ge5=int(values.ge(5).sum()),
                                       fraction=values.ge(5).mean()))
                for day in dates:
                    daily.append(dict(run=run,date=day.date(),readings=int((s.index.normalize()==day).sum()),
                                      valid_bins=b[grid.normalize()==day].count()))
                x.head(60).to_csv(data/f"{run}_preview.csv")
            summary.append(info)
            print(info,flush=True)
for name, records in dict(summary=summary, daily=daily, channels=channels, files=inventory, gaps=gaps, hourly=hourly).items():
    pd.DataFrame(records).to_csv(reports/f"{name}.csv",index=False,float_format="%.3f")
