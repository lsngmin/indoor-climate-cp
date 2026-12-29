"""Temporal replication. Never overwrite the primary windows or results."""
from run_intervals import np, pd, SEEDS, reservoir, timeline, baseline, rescp, METRICS
from predict_svr import svr_model, STEPS
from diagnose_intervals import save


def periods():
    dates = pd.read_csv("reports/windows.csv", parse_dates=["start"])
    for run, start in dates.groupby("run").start.first().items():
        series = pd.read_csv(f"data/{run}_10min.csv", index_col=0, parse_dates=True).hum_upper
        # Earliest disjoint 8-day windows following the original evaluation.
        day = start + pd.Timedelta(days=8)
        while day+pd.Timedelta(days=8) <= series.index.max():
            times = pd.date_range(day,periods=1153,freq="10min")[1:]
            if series.reindex(times).notna().all():
                yield run,day,series.loc[times]
                day += pd.Timedelta(days=8)
            else:
                day += pd.Timedelta(days=1)


def run_period(run, series, nets):
    train = np.arange(11,576-12)
    future = np.r_[576:864-12,864:1152-12]
    assert len(train)==553 and len(future)==552
    vals=series.to_numpy()
    for length in STEPS:
        features=vals[np.arange(11,len(series))[:,None]-np.arange(length)]
        for h in STEPS:
            model=svr_model().fit(features[train-11],vals[train+h])
            point=model.predict(features[future-11])
            g=pd.DataFrame(dict(run=run,lookback=length,horizon=h,
                     split=np.repeat(["cal","test"],276),origin=series.index[future],
                     target_time=series.index[future+h],observed=vals[future+h],
                     prediction=point,residual=vals[future+h]-point))
            counts,past=timeline(g)
            yield from baseline(g,past)
            for seed,network in nets.items():
                frame,_=rescp(g,counts,past,network,seed)
                yield frame


def main():
    nets={s:reservoir(s) for s in SEEDS}
    summaries=[]
    clocks=[]
    for run,day,y in periods():
        f=pd.concat(run_period(run,y,nets),ignore_index=True)
        assert len(f)==16*276*7
        f["mae"]=f.residual.abs()
        two=f[f.horizon==12]
        for offset in (6,7):
            date=day+pd.Timedelta(days=offset)
            last=date+pd.Timedelta(days=1)
            evening=y.loc[date+pd.Timedelta(hours=20,minutes=30):last]
            delta=evening.diff(3)
            onset=delta[delta<=-5].index.min()
            if pd.isna(onset):
                continue
            recovery=evening.loc[onset:]-evening.loc[onset:].cummin()
            back=recovery[recovery>=5].index.min()
            for clock in pd.date_range(last-pd.Timedelta(hours=1),last,freq="10min"):
                for name,g in two[two.target_time==clock].groupby("method"):
                    clocks.append(dict(run=run,date=date.date(),time=clock.strftime("%H:%M"),
                         rebound_at=back.strftime("%H:%M") if pd.notna(back) else "none",
                         method=name,**g[METRICS].mean().to_dict()))
        night=f.target_time.dt.hour.eq(23)
        for scope,mask in [("all",f.horizon>0), ("night",night), ("other",~night)]:
            for (h,method),g in f[mask].groupby(["horizon","method"]):
                summaries.append(dict(run=run,start=day.date(),scope=scope,horizon=h,
                       method=method,targets=g.target_time.nunique(),**g[METRICS+["mae"]].mean().to_dict()))
        print(run,day.date(),flush=True)
    save("repeat_periods",pd.DataFrame(summaries))
    save("repeat_clock",pd.DataFrame(clocks))


if __name__=="__main__":
    main()
