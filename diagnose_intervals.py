"""Stage 10: retrospective diagnostics. Observed stages NEVER enter a forecast."""
from run_intervals import DATA, METRICS, radius
from pathlib import Path
import pandas as pd
import numpy as np

OUT = Path("results/diagnostics")
KEY = ["run", "lookback", "horizon"]
METHODS = ["Split CP", "Rolling CP", "ResCP"]
STEPS = [1,3,6,12]


def save(name, frame):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / (name+".csv"), index=False, float_format="%.7f")


def events(r):
    # Thresholds are descriptive. First drop: decline over 30 min.
    # Rebound: first increase from the running low after that drop.
    frames = []
    for run, group in r.groupby("run"):
        y = pd.read_csv(f"data/{run}_10min.csv", index_col=0, parse_dates=True).hum_upper
        a = pd.DataFrame({"observed_check": y, "delta30": y.diff(3)})
        evenings = group.target_time[group.target_time.dt.hour.eq(23)].dt.normalize().unique()
        assert len(evenings)==2
        for day in evenings:
            evening = a.loc[day+pd.Timedelta(hours=21):day+pd.Timedelta(hours=23,minutes=50)]
            drop = evening[evening.delta30 <= -5].index.min()
            assert pd.notna(drop)
            since = evening.loc[drop:].observed_check
            rebound = since-since.cummin()
            a.loc[evening.index, "drop"] = drop
            a.loc[since.index,"rise"] = rebound.cummax()
        a["run"] = run
        frames.append(a.rename_axis("target_time").reset_index())
    f = r.merge(pd.concat(frames), on=["run","target_time"], validate="many_to_one")
    np.testing.assert_allclose(f.observed, f.observed_check)
    f["change"] = np.select([f.delta30<=-5, f.delta30>=5],["fall","rise"],default="other")
    f["night"] = f.target_time.dt.hour.eq(23)
    f["shared"] = f.groupby(["run","target_time"]).horizon.transform("nunique").eq(4)
    f["phase"] = np.where(f.night,np.where(f.rise>=5,"rebound","low"),"other")
    assert f.loc[f.night,"rise"].notna().all()
    f["lower_margin"] = f.prediction-f.lower
    f["upper_margin"] = f.upper-f.prediction
    f["penalty"] = f.winkler-f.mpiw
    return f


def summarize(f, keys):
    cols = METRICS+["lower_margin","upper_margin","penalty"]
    s = f.groupby(keys)[cols].mean()
    s["targets"] = f.drop_duplicates(list(dict.fromkeys(keys+["run","target_time"]))).groupby(keys).size()
    return s.reset_index()


def compare(f):
    shared = f[f.shared]
    save("matched",summarize(shared,["method","horizon","lookback"]))
    save("matched_change",summarize(shared,["method","horizon","change"]))
    save("matched_horizon",summarize(shared,["method","horizon"]))
    save("matched_lookback",summarize(shared,["method","lookback"]))
    save("by_hour",summarize(f.assign(hour=f.target_time.dt.hour),["method","horizon","hour"]))
    n = f[f.night & f.horizon.eq(12)]
    save("phase",summarize(n,["phase","method"]))
    save("phase_trial",summarize(n,["run","phase","method"]))
    sensitivity = []
    for cut in [3,5,7]:
        temp = n.assign(stage=np.where(n.rise>=cut,"rebound","low"))
        sensitivity.append(summarize(temp,["stage","method"]).assign(threshold=cut))
    save("rebound_check",pd.concat(sensitivity))
    # Shared rows for the exact same SVR forecast, repeated seeds summarized as rates.
    base = f[f.method=="Split CP"].copy()
    base["abs_error"] = base.residual.abs()
    keys = KEY+["target_time"]
    common = f.groupby(keys).picp_pct.max().eq(0).rename("all_miss")
    base = base.join(common,on=keys)
    base["extreme"] = base.abs_error>=base.groupby("horizon").abs_error.transform("quantile",q=.9)
    save("shared_failures",base.groupby(["horizon","extreme"]).agg(
        forecasts=("residual","size"), all_miss=("all_miss","sum"),
        all_miss_pct=("all_miss",lambda x:100*x.mean())).reset_index())
    # Capture gains and losses due only to replacing the fixed calibration window.
    a = base.set_index(keys)
    b = f[f.method=="Rolling CP"].set_index(keys).loc[a.index]
    assert np.array_equal(a.prediction,b.prediction)
    paired = pd.DataFrame(dict(gained=(a.picp_pct < b.picp_pct),lost=(a.picp_pct > b.picp_pct),
                               wider=(b.mpiw-a.mpiw>1e-9),narrower=(b.mpiw-a.mpiw < -1e-9),
                               delta_width=b.mpiw-a.mpiw,delta_score=b.winkler-a.winkler))
    save("rolling_switch",paired.groupby(["run","horizon"]).agg(
        n=("gained","size"), gained=("gained","sum"), lost=("lost","sum"),
        wider=("wider","sum"), narrower=("narrower","sum"),
        width_change=("delta_width","mean"),score_change=("delta_score","mean")).reset_index())
    # Each horizon has the same number of forecasters per method in each clock stratum.
    p = f.groupby(["method","horizon","night"])[["mpiw","penalty","winkler"]].sum()
    p = p.div(p.groupby(level=[0,1]).transform("sum")).mul(100)
    save("night_share",p.reset_index())
    trials = base.groupby("run").abs_error.mean().rename("svr_test_mae")
    save("trials",summarize(f,["run","method"]).join(trials,on="run"))
    # Point error vs amount each side extends beyond SVR, conditioned on observed change.
    save("direction",summarize(shared,["method","change"]))
    # Historical error scale versus held-out scale. Test quantiles are diagnostics only.
    svr = pd.read_csv("data/svr_residuals.csv")
    scales = []
    for key,batch in svr.groupby(KEY):
        early = batch[batch.split=="cal"].residual.to_numpy()
        later = batch[batch.split=="test"].residual.to_numpy()
        scales.append([*key,radius(early),radius(later),np.mean(abs(early)),np.mean(abs(later))])
    save("scale_check",pd.DataFrame(scales,columns=KEY+["cal_radius","test_radius","cal_mae","test_mae"]))
    # Same forecast origins from 10 min before to 120 min after first drop.
    # Only the first evening has follow-up into the next day.
    e, controls = [], []
    for run,g in f.groupby("run"):
        onset = g["drop"].min()
        t = g.assign(minutes=(g.origin-onset).dt.total_seconds()/60)
        e.append(t[t.minutes.between(-10,120)])
        # Same 130-minute follow-up, shifted six hours earlier as a descriptive reference.
        controls.append(t[t.minutes.between(-370,-240)].assign(minutes=lambda x:x.minutes+360))
    e = pd.concat(e)
    assert len(e)==4*16*7*14
    e["minutes"] = e.minutes.astype(int)
    cols = ["run","method","horizon","lookback","seed"]
    e = e.sort_values(cols+["minutes"])
    e["width_ratio"] = e.mpiw/e.groupby(cols).mpiw.transform("first")
    save("response",e.groupby(["method","horizon","minutes"]).agg(
        width=("mpiw","mean"),ratio_median=("width_ratio","median"),
        wider_10pct=("width_ratio",lambda x:100*(x>=1.1).mean())).reset_index())
    first = e[e.width_ratio>=1.1].groupby(cols).minutes.min()
    by_case = e.groupby(cols).size().rename("count").to_frame().join(first)
    save("first_widening",by_case.groupby(["method","horizon"]).agg(
        total=("count","size"),ever=("minutes","count"),
        median_minutes_if_widened=("minutes","median")).reset_index())
    control = pd.concat(controls).sort_values(cols+["minutes"])
    assert len(control)==len(e)
    control["width_ratio"] = control.mpiw/control.groupby(cols).mpiw.transform("first")
    save("earlier_window",control.groupby(["method","horizon","minutes"]).agg(
        width=("mpiw","mean"),ratio_median=("width_ratio","median"),
        wider_10pct=("width_ratio",lambda x:100*(x>=1.1).mean())).reset_index())


def read():
    return events(pd.read_csv(DATA/"predictions.csv",parse_dates=["origin","target_time"],low_memory=False))


def example(f):
    # Same first-night T2 example as Figure 10. Publish diagnostics, not the raw series.
    sub = f[(f.run=="T2") & (f.horizon==12) & (f.lookback==6) & (f.seed<=0)]
    rows = []
    query = sub[sub.method=="ResCP"].sort_values("origin").reset_index(drop=True)
    with np.load(DATA/"T2_L6_H12_S0.npz") as t:
        for clock in ("23:00","23:30"):
            i = query.index[query.target_time.dt.strftime("%H:%M")==clock][0]
            v = query.iloc[i]
            ix, w = t["past"][i], t["weights"][i]
            delta = (v.target_time.to_datetime64()-t["target_time"][ix])/np.timedelta64(1,"m")
            u = t["residual"]
            assert (delta==1440).sum()==1
            for _,row in sub[sub.target_time==v.target_time].iterrows():
                hist = u[:276] if row.method=="Split CP" else u[ix]
                base = dict(target_clock=clock,method=row.method,residual=v.residual,
                            lower_margin=row.lower_margin,upper_margin=row.upper_margin,
                            past_abs_ge=int((abs(hist)>=abs(v.residual)).sum()),
                            previous_day_residual=u[ix[delta==1440]][0])
                if row.method=="ResCP":
                    base.update(day_weight=w[delta==1440][0],top_weight=w.max(),
                                top_lag_minutes=delta[w.argmax()],ess=row.ess,beta=row.beta,
                                lower_mass=w[u[ix]<=v.residual].sum(), upper_mass=w[u[ix]>=v.residual].sum())
                rows.append(base)
    save("example",pd.DataFrame(rows))


if __name__=="__main__":
    forecasts = read()
    compare(forecasts)
    example(forecasts)
