"""Stage 9. Run after run_intervals.py. All time labels refer to the observation."""
from make_figures import (np, pd, plt, INK, TEAL, BLUE, ORANGE, MUTED, STEPS,
                          LABELS, export, table)
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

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


def paired_coverage(df):
    # Pair forecasts within each crop cycle, lookback and horizon.
    keys = ["lookback", "horizon"]
    hits = df[df.method.isin(METHODS[:2])].pivot(
        index=keys + ["run", "target_time"], columns="method", values="picp_pct")
    assert hits.isin([0, 100]).all().all()
    split, rolling = (hits[m].eq(100) for m in METHODS[:2])
    counts = pd.DataFrame(dict(both=split & rolling, split_only=split & ~rolling,
                               rolling_only=~split & rolling, neither=~split & ~rolling))
    counts = counts.groupby(level=keys).sum()
    assert len(counts) == 16 and counts.sum(axis=1).eq(1104).all()
    counts.index = counts.index.set_names(["lookback_min", "horizon_min"])
    out = counts.reset_index()
    out[["lookback_min", "horizon_min"]] *= 10
    table(out, "paired_coverage")


def grid(c):
    avg = c.groupby(["method", "lookback", "horizon"])[METRICS].mean()
    table(avg.reset_index(), "interval_grid")
    fig, axes = plt.subplots(3, 4, figsize=(13.4, 8.4), sharex=True, sharey="row")
    fig.subplots_adjust(top=.852, left=.077, right=.99, bottom=.115, hspace=.19, wspace=.09)
    limits = [(85, 91.4), (.7, 9.1), (4, 19)]
    ticks = [[86, 88, 90], [2, 4, 6, 8], [5, 9, 13, 17]]
    styles = ["-", (0, (4, 2)), (0, (6, 2, 1.5, 2))]
    for i, key in enumerate(METRICS):
        for j, look in enumerate(STEPS):
            ax = axes[i, j]
            ax.set(xlim=(-.32, 3.32), ylim=limits[i], yticks=ticks[i])
            ax.set_xticks(range(4), LABELS, fontsize=11)
            ax.tick_params(pad=6)
            ax.grid(axis="y", lw=.8)
            if i == 0:
                ax.set_title(LABELS[j]+" lookback", fontsize=15, pad=11)
                ax.axhline(90, color="#667889", lw=1.6, ls=(0, (2, 2)), label="90% target", zorder=1)
            if j == 0:
                ax.set_ylabel(LABEL[i], fontsize=13, weight="bold", color=INK)
            # Nested markers keep coincident values on the same horizon tick.
            for k, method in enumerate(METHODS):
                series = avg.loc[(method, look), key].loc[STEPS]
                ax.plot(range(4), series, color=COLORS[k], lw=[2.5, 1.9, 1.9][k],
                        ls=styles[k], label=method, marker=MARKS[k], ms=[11, 6.6, 5][k],
                        mfc=["white", "white", ORANGE][k], mec=COLORS[k], mew=[1.8, 1.6, 1.2][k])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[1:]+handles[:1], labels[1:]+labels[:1], loc="upper center",
               ncols=4, fontsize=14, frameon=False, handlelength=3)
    fig.text(.535, .028, "Forecast horizon", ha="center", fontsize=14, color=INK)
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
    keys = ["lookback", "horizon", "method"]
    summaries = []
    for scope, subset in [("all", d), ("shared", common)]:
        # Each target time has equal weight, including the five ResCP replicates.
        per_time = subset.groupby(keys + ["run", "target_time"])[fields].mean()
        group = per_time.groupby(level=keys)
        stats = group.mean()
        stats.insert(0, "target_count", group.size())
        assert len(stats) == 48
        np.testing.assert_allclose(stats[fields].sum(axis=1), 100)
        expected = check[check.scope == scope].set_index(["horizon", "method"]).sort_index()
        np.testing.assert_allclose(stats.groupby(level=["horizon", "method"]).mean()[fields],
                                   expected[fields], atol=1e-6)
        summaries.append(stats.reset_index().assign(scope=scope))
    grid = pd.concat(summaries, ignore_index=True)
    table(grid, "interval_night_grid")
    all_times = grid[grid.scope == "all"]
    counts = all_times.groupby("horizon").target_count.first().loc[STEPS]
    ticks = [f"{label}\nn = {n}" for label, n in zip(LABELS, counts)]
    titles = ["Below lower limit", "Inside interval", "Above upper limit"]
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(top=.892, left=.123, right=.99, bottom=.146, hspace=.162, wspace=.062)
    cmap = LinearSegmentedColormap.from_list(
        "sea", ["#f5f9fc", "#d5edea", "#88cdc5", "#398b99", "#155274", "#102d4a"])
    norm = Normalize(0, 70)
    assert all_times[fields].max().max() <= norm.vmax
    for i, key in enumerate(fields):
        for j, method in enumerate(METHODS):
            ax = axes[i, j]
            values = all_times[all_times.method == method].pivot(
                index="lookback", columns="horizon", values=key).loc[STEPS, STEPS].to_numpy()
            mesh = ax.pcolormesh(values, cmap=cmap, norm=norm, edgecolors="white", linewidth=1.5)
            for (r, c), value in np.ndenumerate(values):
                ax.text(c+.5, r+.5, f"{value:.2f}", ha="center", va="center", fontsize=12.5,
                        color="white" if value >= 43 else "#0a2439")
            ax.set_xticks(np.arange(4)+.5, ticks, fontsize=11)
            ax.set_yticks(np.arange(4)+.5, LABELS, fontsize=12)
            ax.tick_params(pad=6)
            ax.set(ylim=(4, 0))
            ax.spines["bottom"].set_visible(False)
            if i == 0:
                ax.set_title(method, color=COLORS[j], fontsize=15, pad=10)
            if j == 0:
                ax.set_ylabel(titles[i], fontsize=13, color=INK, weight="bold", labelpad=12)
    fig.text(.093, .926, "Lookback", ha="center", weight="bold", fontsize=12, color=MUTED)
    cb = fig.colorbar(mesh, cax=fig.add_axes([.349, .983, .407, .015]),
                      orientation="horizontal", ticks=np.arange(0, 71, 10))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10)
    fig.text(.335, .99, "Share (%)", ha="right", va="center", fontsize=11, color=MUTED)
    fig.text(.54, .024, "Forecast horizon     /     n = observation times across four crop cycles",
             ha="center", color=MUTED, fontsize=12)
    export(fig,"fig09_night")


def examples(df):
    selected = df[(df.lookback==3)&(df.horizon==1)&(df.seed<=0)]
    table(selected.loc[selected.groupby("run").target_time.transform("min").dt.normalize()
                       .add(pd.Timedelta(days=1)).sub(selected.target_time).dt.total_seconds()
                       .between(-3600, 10800),
                       ["run", "method", "seed", "origin", "target_time", "observed",
                        "prediction", "lower", "upper", "picp_pct"]], "interval_examples")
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
    paired_coverage(rows)
    grid(conditions)
    night(rows)
    examples(rows)
