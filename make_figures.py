"""Run after validate_models.py and predict_svr.py, from the repository root."""
from pathlib import Path
import os

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

OUT = Path("figures")
OUT.mkdir(exist_ok=True)
INK, BLUE, TEAL, ORANGE, MUTED = "#152e44", "#30629b", "#00796d", "#bf5417", "#465e72"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#bac9d0", "axes.axisbelow": True, "grid.color": "#e0e8ed",
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlepad": 10, "axes.labelpad": 8,
    "pdf.fonttype": 42, "svg.hashsalt": "indoor-climate", "svg.fonttype": "path",
    "figure.facecolor": "white", "savefig.facecolor": "white",
})
STEPS = [1, 3, 6, 12]
LABELS = ["10 min", "30 min", "1 h", "2 h"]


CAPTIONS = {
    1: "Experimental workflow",
    2: "Relative humidity across four crop cycles",
    3: "Forecast errors by validation fold",
    4: "Test errors by lookback window and forecast horizon",
    5: "Distributions of signed and absolute forecast errors by horizon",
    6: "Autocorrelation of signed and absolute forecast errors by lag",
    7: "Mean absolute error by hour of observation",
    8: "Coverage, mean interval width and Winkler score by forecast horizon",
    9: "Calibration performance by lookback window and forecast horizon",
    10: "Coverage and direction of interval misses from 23:00 to 23:59",
    11: "Observed humidity and two-hour prediction intervals on the first test night of each crop cycle",
    12: "Coverage by direction of humidity change over 30 minutes",
    13: "Coverage gains and losses when switching from Split CP to Rolling CP",
    14: "Width of two-hour prediction intervals before and after a humidity drop",
    15: "Coverage and distances from the SVR forecast to the interval bounds before and after rebound",
    16: "Post-rebound performance under alternative interval calibration settings",
}


def export(fig, name):
    for fmt in ["svg", "pdf"]:
        path = OUT / f"{name}.{fmt}"
        if fmt == "pdf":
            number = int(name[3:5])
            caption = f"Fig. {number}. {CAPTIONS[number]}"
            fig.canvas.draw()
            box = fig.get_tightbbox(fig.canvas.get_renderer())
            width, height = fig.get_size_inches()
            fig.text((box.x0 + box.width/2)/width, (box.y0-.20)/height,
                     caption, ha="center", va="top", family="STIXGeneral", fontsize=13)
            fig.savefig(path, bbox_inches="tight", pad_inches=.18,
                        metadata={"Title": caption, "Author": "SeungMin Lee"})
            continue
        fig.savefig(path, bbox_inches="tight", pad_inches=.18)
        if fmt == "svg":
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_bytes("".join(line.rstrip()+"\n" for line in lines).encode())
    plt.close(fig)


def table(frame, name):
    frame.to_csv(f"results/{name}.csv", index=False, float_format="%.6f")


def climate():
    windows = pd.read_csv("reports/windows.csv", parse_dates=["start"])
    fig, axes = plt.subplots(4, 1, figsize=(11, 6), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=.15)
    for ax, (run, start) in zip(axes, windows.groupby("run").start.first().items(), strict=True):
        rh = pd.read_csv(f"data/{run}_10min.csv", index_col=0, parse_dates=True).hum_upper
        times = pd.date_range(start, periods=8*144+1, freq="10min")[1:]
        y = rh.loc[times].to_numpy()
        assert np.isfinite(y).all()
        ax.axvspan(4, 6, color="#e3f4f0")
        ax.axvspan(6, 8, color="#e8eff9")
        ax.plot(np.arange(1, len(y)+1)/144, y, lw=1.15, color=INK)
        ax.set(xlim=(0, 8), ylim=(39, 79), yticks=[45, 60, 75], xticks=range(9))
        ax.grid(axis="y")
        ax.set_ylabel(run, rotation=0, labelpad=21, va="center", weight="bold", color=INK)
    for x, label, color in [(.25,"Training",INK),(.625,"Calibration",TEAL),(.875,"Test",BLUE)]:
        axes[0].text(x, 1.13, label, transform=axes[0].transAxes, ha="center", color=color, weight="bold")
    axes[-1].set_xlabel("Elapsed time (days)")
    fig.text(.002, .5, "Relative humidity (%)", rotation=90, va="center", color=MUTED)
    export(fig, "fig02_humidity")


def validation_sensitivity():
    valid = pd.read_csv("data/validation.csv")
    # Re-aggregate existing validation errors, omitting one cycle at a time.
    checks = []
    for omit in [0,1,2,3,4]:
        for day in [0,3,4]:
            subset = valid.loc[valid.run != omit]
            if day:
                subset = subset.loc[subset.day == day]
            averages = subset.groupby("model").mae.mean().sort_values()
            for rank, (model, mae) in enumerate(averages.items(),1):
                checks.append((f"T{omit}" if omit else "None", f"Fold {day-2}" if day else "Both",
                               model,mae,rank))
    table(pd.DataFrame(checks,columns=["omitted_cycle","validation","model","mae_pp","rank"]),
          "validation_sensitivity")


def validation():
    v = pd.read_csv("data/validation.csv")
    assert v.groupby(["run", "L", "h", "model"]).size().eq(2).all()
    summary = v.groupby("model")[["mae", "mse"]].mean().sort_values("mae")
    summary["rmse"] = np.sqrt(summary.pop("mse"))
    by_condition = v.groupby(["run", "L", "h", "model"]).mae.mean().unstack()
    summary["mae_wins"] = by_condition.eq(by_condition.min(axis=1), axis=0).sum()
    folds = v.groupby(["day", "model"])[["mae", "mse"]].mean()
    folds["rmse"] = np.sqrt(folds.pop("mse"))
    assert set(folds.index.levels[0]) == {3, 4}
    for day in (3, 4):
        summary[f"fold{day-2}_mae"] = folds.loc[day, "mae"]
        summary[f"fold{day-2}_rmse"] = folds.loc[day, "rmse"]
    table(summary.reset_index(), "model_selection")

    # Dot plots allow a local scale for each metric without truncating bars.
    fig = plt.figure(figsize=(12.8, 3.45))
    panels = [
        (.095, "fold1_mae", [1.55, 1.65, 1.75]),
        (.307, "fold1_rmse", [3.2, 3.45, 3.7]),
        (.555, "fold2_mae", [.6, .9, 1.2]),
        (.767, "fold2_rmse", [2., 2.2, 2.4]),
    ]
    for left, title in [(.084, "(a)  Fold 1"), (.544, "(b)  Fold 2")]:
        fig.text(left+.21, .95, title, ha="center", va="center", weight="bold", size=15)
        fig.add_artist(mpl.lines.Line2D([left,left+.42], [.877,.877], color="#9fafbb", lw=.9))
    fig.add_artist(mpl.lines.Line2D([.524,.524], [.05,.99], color="#cad6df", lw=1))
    for k, (left, key, ticks) in enumerate(panels):
        ax = fig.add_axes([left, .15, .132, .585])
        values = summary[key]
        ax.set_title(key.split("_")[1].upper()+" (pp)", size=12, pad=9)
        pad = .045*(ticks[-1]-ticks[0])
        ax.set(xlim=(ticks[0]-pad, ticks[-1]+pad), ylim=(4.55, -.55))
        ax.set_xticks(ticks, [f"{x:.2f}" for x in ticks], fontsize=10)
        ax.set_yticks(range(5), summary.index if k==0 else [""]*5, color=INK)
        ax.tick_params(axis="y", pad=9)
        ax.tick_params(axis="x", pad=7)
        ax.grid(axis="x", lw=.7)
        for i, val in enumerate(values):
            best = val == values.min()
            ax.axhline(i, color="#d5e0e6", lw=.9, zorder=1)
            ax.scatter(val, i, s=88 if best else 56, color=TEAL if best else "#6887a0",
                       marker="D" if best else "o", edgecolor="white", linewidth=.8, zorder=3)
            ax.text(1.055, i, f"{val:.4f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=11, color=TEAL if best else INK, weight="bold" if best else "normal")
    export(fig, "fig03_models")


def heatmaps(rows):
    scores = rows.groupby(["split", "lookback", "horizon"]).agg(
        n=("residual", "size"), mae=("absolute", "mean"), mse=("square", "mean"))
    scores["rmse"] = np.sqrt(scores.pop("mse"))
    assert scores.n.eq(1104).all() and len(scores) == 32
    table(scores.reset_index(), "input_horizon")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    ramp = LinearSegmentedColormap.from_list("sea", ["#f0f6f8", "#9edbd1", "#237d82", "#163755"])
    for ax, metric in zip(axes, ["mae", "rmse"]):
        values = scores.loc["test", metric].unstack().loc[STEPS, STEPS].to_numpy()
        mesh = ax.pcolormesh(values, cmap=ramp, linewidth=2, edgecolors="white")
        scale = ax.inset_axes([.08, -.31, .84, .045])
        ticks = np.linspace(*mesh.get_clim(), 3)
        bar = fig.colorbar(mesh, cax=scale, orientation="horizontal", ticks=ticks, format="%.3f")
        bar.outline.set_visible(False)
        scale.tick_params(labelsize=10, pad=4)
        for (i, j), val in np.ndenumerate(values):
            best = val == values[:, j].min()
            ax.text(j+.5, i+.5, f"{val:.3f}", ha="center", va="center",
                    color="white" if mesh.norm(val) > .57 else INK,
                    weight="bold" if best else "normal", fontsize=13)
            if best:
                ax.add_patch(plt.Rectangle((j+.045, i+.045), .91, .91, fill=False,
                                           lw=2.2, edgecolor="#f5a131"))
        ax.set_xticks(np.arange(4)+.5, LABELS)
        ax.set_yticks(np.arange(4)+.5, LABELS)
        ax.set(title=metric.upper()+" (pp)", xlabel="Forecast horizon", ylim=(4,0))
        ax.spines["bottom"].set_visible(False)
    axes[0].set_ylabel("Lookback")
    fig.subplots_adjust(wspace=.25)
    export(fig, "fig04_errors")


def distribution(test):
    groups = [test.loc[test.horizon==h, "residual"].to_numpy() for h in STEPS]
    stats = []
    for h, a in zip(STEPS, groups):
        for name, vals in [("residual", a), ("absolute", np.abs(a))]:
            stats.append(dict(horizon_minutes=h*10, series=name, n=len(vals),
                              **{f"p{q:02d}":np.percentile(vals,q) for q in [5,25,50,75,95]}))
    table(pd.DataFrame(stats), "error_quantiles")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    violin = left.violinplot(groups, orientation="horizontal", widths=.86,
                             showextrema=False, points=400)
    for body in violin["bodies"]:
        body.set(facecolor="#86cfc2", edgecolor=TEAL, alpha=.92, linewidth=1)
    left.axvline(0, lw=1, color=INK, ls="--")
    for i, a in enumerate(groups, 1):
        lo, median, hi = np.percentile(a, [5,50,95])
        left.hlines(i, lo, hi, color=INK, lw=2)
        left.scatter(median, i, color="white", edgecolors=INK, s=43, zorder=4)
    left.set(title="Signed residual", xlabel="Observed minus predicted (pp)", xlim=(-22,19),
             xticks=range(-20,20,5), ylabel="Forecast horizon")
    right.boxplot([abs(a) for a in groups], orientation="horizontal", whis=[5,95],
                  showfliers=False, patch_artist=True, widths=.46,
                  medianprops=dict(color=INK,lw=2), boxprops=dict(facecolor="#b6d6ef",edgecolor=BLUE),
                  whiskerprops=dict(color=BLUE,lw=1.7),capprops=dict(color=BLUE,lw=1.7))
    right.set(title="Absolute error", xlabel="Distance from observed humidity (pp)", xlim=(-.15,8))
    left.set_yticks(range(1,5), LABELS)
    left.invert_yaxis()
    for ax in (left, right):
        ax.grid(axis="x")
    export(fig, "fig05_distribution")


def autocorrelation(test):
    records = []
    for (run, lookback, h), group in test.groupby(["run","lookback","horizon"]):
        g = group.sort_values("origin")
        assert len(g)==276 and g.origin.diff().iloc[1:].eq(pd.Timedelta(minutes=10)).all()
        for key in ["residual", "absolute"]:
            x = g[key].to_numpy()
            x = x-x.mean()
            corr = np.correlate(x, x, mode="full")[len(x)-1:]
            assert corr[0]>0
            for lag in range(1,37):
                records.append([run, lookback, h, key, lag*10, corr[lag]/corr[0]])
    acf = pd.DataFrame(records, columns=["run","lookback","horizon","series","lag_minutes","acf"])
    table(acf, "acf_by_condition")
    means = acf.groupby(["horizon","series","lag_minutes"]).acf.mean().unstack("series")
    table(means.reset_index(), "acf_mean")
    fig, axes = plt.subplots(2,2,figsize=(11,6), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=.37, wspace=.12)
    for ax,h,label in zip(axes.flat, STEPS, LABELS):
        a = means.loc[h]
        ax.axhline(0, color="#869daa", lw=1)
        ax.axvline(h/6, color=MUTED, lw=1.2, linestyle=":", label="Forecast horizon")
        ax.plot(a.index/60, a.residual, label="Signed residual", color=BLUE, lw=2.3)
        ax.plot(a.index/60, a.absolute, label="Absolute error", color=ORANGE, lw=2.3, ls="--")
        ax.set(xticks=range(7), xlim=(0,6.05), ylim=(-.4,1),
               yticks=[-.3,0,.3,.6,.9], title=label+" ahead")
        ax.grid(axis="y")
    fig.text(.025,.5,"Mean autocorrelation", rotation=90,va="center",color=MUTED)
    fig.text(.51,.012,"Time lag (hours)",ha="center",color=MUTED)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5,.966),frameon=False,ncols=3)
    export(fig, "fig06_acf")


def hourly_errors(test):
    # Each target time has four forecasts, one per lookback. Count joint misses once.
    keys = ["run", "horizon", "target_time"]
    assert test.groupby(keys).lookback.nunique().eq(4).all()
    assert not test.duplicated(keys + ["lookback"]).any()
    cutoff = test.groupby("horizon").absolute.transform("quantile", q=.9)
    events = test.assign(large=test.absolute >= cutoff).groupby(keys).agg(
        mae=("absolute", "mean"), all_four_large=("large", "all")).reset_index()
    events["hour"] = events.target_time.dt.hour
    hourly = events.groupby(["run", "horizon", "hour"]).agg(
        target_count=("mae", "size"), mae=("mae", "mean"),
        all_four_large=("all_four_large", "sum")).reset_index()
    table(hourly, "hourly_errors")
    pooled = events.groupby(["horizon", "hour"]).mae.mean()
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.8), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=.39, wspace=.11)
    for ax, h, label in zip(axes.flat, STEPS, LABELS):
        values = pooled.loc[h]
        peak = values.idxmax()
        ax.bar(values.index, values, width=.8,
               color=[ORANGE if i == peak else BLUE for i in values.index])
        ax.text(peak, values.max()+.2, f"{values.max():.2f}", ha="center",
                color=ORANGE, weight="bold", fontsize=11)
        ax.set(xticks=[0, 4, 8, 12, 16, 20, 23], yticks=range(0,9,2),
               ylim=(0,9.4), xlim=(-.8,24.3), title=label+" ahead")
        ax.grid(axis="y")
    fig.text(.04,.5,"Mean absolute error (pp)", rotation=90, va="center",color=MUTED)
    fig.text(.51,.01,"Hour of observation (logger time)",ha="center",color=MUTED)
    export(fig, "fig07_hourly")


if __name__ == "__main__":
    rows = pd.read_csv("data/svr_residuals.csv", parse_dates=["origin", "target_time"])
    rows["absolute"] = rows.residual.abs()
    rows["square"] = rows.residual**2
    test = rows[rows.split=="test"]
    climate()
    validation_sensitivity()
    validation()
    heatmaps(rows)
    distribution(test)
    autocorrelation(test)
    hourly_errors(test)
