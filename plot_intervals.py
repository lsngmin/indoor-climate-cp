"""Stage 9. Run after run_intervals.py. All time labels refer to the observation."""
from make_figures import (np, pd, plt, INK, TEAL, BLUE, ORANGE, MUTED, STEPS,
                          LABELS, LinearSegmentedColormap, export, table)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm, Normalize

METHODS = ["Split CP", "Rolling CP", "ResCP"]
COLORS = [BLUE, TEAL, ORANGE]
MARKS = ["o", "s", "D"]
METRICS = ["picp_pct", "mpiw", "winkler"]
LABEL = ["Coverage (%)", "Mean width (pp)", "Winkler score"]
INDEX = ["run", "lookback", "horizon", "method"]


def read_results():
    df = pd.read_csv("data/intervals/predictions.csv", parse_dates=["origin", "target_time"],
                     low_memory=False)
    assert len(df) == 448*276 and df.split.eq("test").all()
    assert not df.duplicated(INDEX + ["seed", "target_time"]).any()
    assert df.groupby(INDEX + ["seed"]).size().eq(276).all()
    assert (df.target_time-df.origin == pd.to_timedelta(10*df.horizon, unit="min")).all()
    low = df.observed < df.lower
    high = df.observed > df.upper
    df["below_pct"], df["above_pct"] = 100*low, 100*high
    df["picp_pct"] = 100*(~low & ~high)
    df["mpiw"] = df.upper-df.lower
    df["winkler"] = df.mpiw+20*((df.lower-df.observed).clip(lower=0)
                                +(df.observed-df.upper).clip(lower=0))
    cols = METRICS+["below_pct", "above_pct"]
    runs = df.groupby(INDEX+["seed"])[cols].mean()
    conditions = runs.groupby(INDEX).mean().reset_index()
    assert len(conditions) == 192
    for filename, group in [("conditions", INDEX), ("horizons", ["horizon", "method"]),
                            ("summary", ["method"])]:
        check = pd.read_csv(f"results/interval_{filename}.csv").set_index(group).sort_index()
        measured = conditions.groupby(group)[cols].mean()
        assert measured.index.equals(check.index)
        np.testing.assert_allclose(measured, check[cols], atol=5.1e-7, rtol=0)
    table(conditions.groupby(["run", "method"])[cols].mean().reset_index(), "interval_trials")
    table(runs.loc[runs.index.get_level_values("method")=="ResCP"].groupby("seed").mean()
          .reset_index(), "rescp_seeds")
    # Paired comparisons keep the same trial, history length and forecast horizon.
    pairs = conditions.pivot(index=INDEX[:3], columns="method", values=METRICS)
    counts = []
    for base in METHODS[:2]:
        for key in METRICS:
            diff = pairs[key]["ResCP"] - pairs[key][base]
            counts.append(dict(reference=base, metric=key, lower=int((diff < 0).sum()),
                               equal=int((diff == 0).sum()), higher=int((diff > 0).sum())))
    table(pd.DataFrame(counts), "rescp_pairs")
    return df, conditions


def horizons(c):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    avg = c.groupby(["method", "horizon"])[METRICS].mean()
    for ax, key, title in zip(axes, METRICS, LABEL):
        ax.grid(axis="y")
        for method, color, marker in zip(METHODS, COLORS, MARKS):
            series = avg.loc[method, key].loc[STEPS]
            ax.plot(range(4), series, color=color, marker=marker, ms=7, lw=2.1,
                    markeredgecolor="white", markeredgewidth=.7, label=method)
        ax.set_xticks(range(4), LABELS, fontsize=11)
        ax.set(title=title, xlim=(-.25, 3.25))
    axes[0].set(ylim=(84.8,91.2), yticks=[85,86,87,88,89,90,91])
    axes[0].axhline(90, color=MUTED, ls="--", lw=1.4, zorder=1, label="90% target")
    axes[1].set(ylim=(0,9),yticks=range(0,9,2))
    axes[2].set(ylim=(4,19),yticks=range(5,19,3))
    fig.subplots_adjust(wspace=.24)
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=4, loc="lower center",
               bbox_to_anchor=(.5,1.03), frameon=False)
    fig.text(.51,-.065,"Forecast horizon",ha="center",color=MUTED)
    export(fig, "fig07_horizons")


def grid(c):
    avg = c.groupby(["method", "lookback", "horizon"])[METRICS].mean()
    table(avg.reset_index(), "interval_grid")
    fig, axes = plt.subplots(3,3,figsize=(12,9.2), sharex=True, sharey=True)
    heat = LinearSegmentedColormap.from_list("sea", ["#eff6f8","#a8dcd6","#337e89","#173857"])
    diverge = LinearSegmentedColormap.from_list("target", ["#a13e12","#f9c893","#fbfbf6","#7cb4cc","#195386"])
    for i, (key, label) in enumerate(zip(METRICS, LABEL)):
        norm = TwoSlopeNorm(vmin=85, vcenter=90, vmax=95) if i==0 else Normalize(avg[key].min(),avg[key].max())
        cmap = diverge if i==0 else heat
        for j, method in enumerate(METHODS):
            ax = axes[i,j]
            values = avg.loc[method, key].unstack().loc[STEPS,STEPS].to_numpy()
            ax.pcolormesh(values,cmap=cmap,norm=norm,edgecolors="white",linewidth=1.5)
            for (y,x),v in np.ndenumerate(values):
                lum = np.dot(cmap(norm(v))[:3], [.2126,.7152,.0722])
                ax.text(x+.5,y+.5,format(v,".1f" if i==0 else ".2f"),
                        color=INK if lum>.56 else "white",ha="center",va="center",fontsize=12)
            ax.set_xticks(np.arange(4)+.5,LABELS,fontsize=11)
            ax.set_yticks(np.arange(4)+.5,LABELS,fontsize=11)
            ax.set(ylim=(4,0))
            ax.spines["bottom"].set_visible(False)
            if not i:
                ax.set_title(method, color=COLORS[j])
            if not j:
                ax.set_ylabel(label, weight="bold",labelpad=12,color=INK)
    fig.subplots_adjust(wspace=.07,hspace=.15)
    fig.text(.513,.041,"Forecast horizon",ha="center",color=MUTED)
    fig.text(.003,.5,"Lookback",rotation=90,ha="center",va="center",color=MUTED)
    export(fig, "fig08_grid")


def night(df):
    d = df.loc[df.target_time.dt.hour.eq(23)].copy()
    # Match by run and target timestamp, never by row number or forecast origin.
    d["shared"] = d.groupby(["run","target_time"]).horizon.transform("nunique").eq(4)
    common = d[d.shared]
    assert len(common[["run","target_time"]].drop_duplicates()) == 24
    a = common.groupby(["horizon","method"]).picp_pct.mean().unstack().loc[STEPS,METHODS]
    full = d[d.horizon.eq(12)]
    assert len(full[["run","target_time"]].drop_duplicates())==48
    assert full.groupby(["run","lookback","target_time"]).below_pct.nunique().eq(1).all()
    fields = ["below_pct", "picp_pct", "above_pct"]
    b = full.groupby("method")[fields].mean().loc[METHODS]
    np.testing.assert_allclose(b.sum(axis=1),100)
    check = pd.read_csv("results/interval_by_time.csv").query("period=='23:00-23:59'")
    np.testing.assert_allclose(a,check.query("scope=='shared'").pivot(
        index="horizon",columns="method",values="picp_pct").loc[STEPS,METHODS],atol=1e-6)
    np.testing.assert_allclose(b,check.query("scope=='all' and horizon==12").set_index("method")
                               .loc[METHODS,fields],atol=1e-6)
    table(full.groupby(["run","method"])[METRICS+fields[::2]].mean().reset_index(), "interval_night_trials")
    fig, (left,right) = plt.subplots(1,2,figsize=(12,4),gridspec_kw={"width_ratios":[1,1.2]})
    for i,(method,color) in enumerate(zip(METHODS,COLORS)):
        bars = left.bar(np.arange(4)+.25*(i-1), a[method], width=.225,color=color,label=method)
        left.bar_label(bars, fmt="%.1f", fontsize=8.5, padding=3, color=INK, rotation=90)
    left.set_xticks(range(4), LABELS)
    left.set(ylim=(0,50),ylabel="Coverage (%)", xlabel="Forecast horizon",
             title="23:00–23:59  /  24 matched times")
    left.grid(axis="y")
    left.legend(loc="upper center",bbox_to_anchor=(.5,-.27),ncols=3,frameon=False,
                handlelength=1,columnspacing=1,fontsize=11)
    pos = np.zeros(3)
    for key,color,name in zip(fields,["#4c547e","#bde4cf","#aa415b"],["Below","Inside","Above"]):
        widths = b[key].to_numpy()
        right.barh(range(3),widths,left=pos,color=color,height=.52,label=name)
        for i,w in enumerate(widths):
            small = w<10
            right.text(pos[i]+w/2, i-.38 if small else i,f"{w:.2f}",ha="center",va="center",
                       color=INK if key=="picp_pct" else "white",fontsize=11,weight="bold")
        pos += widths
    right.set_yticks(range(3), METHODS)
    right.set(xlim=(0,100),ylim=(2.55,-.55),xlabel="Share of forecasts (%)",
              title="2 h ahead  /  48 times at 23:00–23:59")
    right.legend(loc="upper center",bbox_to_anchor=(.5,-.27),ncols=3,frameon=False)
    fig.subplots_adjust(wspace=.36)
    export(fig,"fig09_night")


def examples(df):
    selected = df[(df.lookback==6)&(df.horizon==12)&(df.seed<=0)]
    fig, axes = plt.subplots(4,3,figsize=(12,8.3),sharex=True,sharey=True)
    for i,run in enumerate(["T1","T2","T3","T4"]):
        one = selected[selected.run==run]
        midnight = one.target_time.min().normalize()+pd.Timedelta(days=1)
        x = (one.target_time-midnight).dt.total_seconds()/3600
        for j,(method,color) in enumerate(zip(METHODS,COLORS)):
            ax = axes[i,j]
            g = one[(one.method==method)&x.between(-3,1)].sort_values("target_time")
            assert len(g)==25 and g.lower.min()>39 and g.upper.max()<77
            times = x.loc[g.index].to_numpy()
            ax.axvspan(-1,0,color="#fdf0dd")
            ax.fill_between(times,g.lower,g.upper,color=color,alpha=.23)
            for col in ["lower","upper"]:
                ax.plot(times,g[col],color=color,lw=1)
            ax.plot(times,g.observed,color=INK,lw=1.7)
            miss = ~g.observed.between(g.lower,g.upper)
            ax.scatter(times[miss],g.observed[miss],s=22,color="#ad2352",edgecolors="white",lw=.5,zorder=4)
            ax.set_xticks([-3,-2,-1,0,1],["21:00","22:00","23:00","00:00","01:00"],fontsize=10)
            ax.set(ylim=(39,77),xlim=(-3.1,1.1),yticks=[45,55,65,75])
            ax.grid(axis="y")
            if not i:
                ax.set_title(method,color=color)
            if not j:
                ax.set_ylabel(run+"\n"+g.target_time.min().strftime("%m-%d"),rotation=0,
                              labelpad=31,va="center",weight="bold",color=INK)
    fig.subplots_adjust(wspace=.12,hspace=.14)
    fig.legend(handles=[Line2D([],[],color=INK,label="Observed"),
                Patch(facecolor="#9eb6bf",label="Prediction interval"),
                Line2D([],[],marker="o",ls="",color="#ad2352",label="Outside interval"),
                Patch(facecolor="#fdf0dd",label="23:00–23:59")],
                loc="lower center",bbox_to_anchor=(.51,.937),ncols=4,frameon=False)
    fig.text(-.011,.5,"Relative humidity (%)",rotation=90,va="center",color=MUTED)
    fig.text(.51,.035,"Observation time  /  First test night, 2022",ha="center",color=MUTED)
    export(fig,"fig10_examples")


if __name__ == "__main__":
    rows, conditions = read_results()
    horizons(conditions)
    grid(conditions)
    night(rows)
    examples(rows)
