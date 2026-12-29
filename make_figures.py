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
    5: "Residual and absolute error distributions by lookback window and forecast horizon",
    6: "Forecast error autocorrelation by lookback window and forecast horizon",
    7: "Hourly mean absolute error by crop cycle and forecast horizon",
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
    from scipy.stats import gaussian_kde

    # Keep the pooled summary for readers comparing results by horizon alone.
    pooled = []
    for h in STEPS:
        a = test.loc[test.horizon == h, "residual"].to_numpy()
        for name, vals in [("residual", a), ("absolute", np.abs(a))]:
            pooled.append(dict(horizon_minutes=h*10, series=name, n=len(vals),
                               **{f"p{q:02d}": np.percentile(vals, q) for q in [5,25,50,75,95]}))
    table(pd.DataFrame(pooled), "error_quantiles")

    fig, axes = plt.subplots(2, 4, figsize=(13.3, 8.05))
    fig.subplots_adjust(left=.10, right=.98, top=.87, bottom=.065, wspace=.135, hspace=.60)
    legends = [
        "Dot: median     •     Line: 5th–95th percentiles     •     Value: 5th percentile",
        "Box: middle 50%     •     Whiskers: 5th–95th percentiles     •     Value: 95th percentile",
    ]
    for r, title in enumerate(["(a)  Signed residuals (pp)", "(b)  Absolute errors (pp)"]):
        y = [.966, .471][r]
        fig.text(.027, y, title, fontsize=15, weight="bold", va="center")
        fig.text(.98, y, legends[r], ha="right", color=MUTED, fontsize=10.4, va="center")
        fig.add_artist(mpl.lines.Line2D([.027,.98], [y-.028]*2, transform=fig.transFigure,
                                       lw=.85, color="#bbcad4"))
        fig.text(.024, [.715,.22][r], "Lookback", rotation=90, va="center", weight="bold", fontsize=11.5)
        for j, ax in enumerate(axes[r]):
            ax.set(ylim=(3.54,-.54))
            ax.set_yticks(range(4), LABELS if j == 0 else [""]*4, color=INK)
            ax.tick_params(pad=6, labelsize=10.5)
            ax.set_xlim((-8.8,4.35) if r == 0 else (-.25,8.25))
            ax.set_xticks([-8,-4,0,4] if r == 0 else [0,2,4,6,8])
            ax.set_title(LABELS[j]+" ahead", fontsize=12.5, pad=11)
            ax.grid(axis="x", lw=.75)
            if r == 0:
                ax.axvline(0, ls=(0,(3,3)), lw=1, color="#8398a3")

    stats = []
    for j, h in enumerate(STEPS):
        signed, absolute = axes[:, j]
        for i, lookback in enumerate(STEPS):
            group = test[(test.horizon == h) & (test.lookback == lookback)]
            assert len(group) == 1104 and group.groupby("run").size().eq(276).all()
            a = group.residual.to_numpy()
            errors = np.abs(a)
            # Estimate density on all observations, showing only the central 90%.
            lo, mid, hi = np.percentile(a, [5,50,95])
            x = np.linspace(lo, hi, 400)
            density = gaussian_kde(a)(x)
            width = .33*density/density.max()
            signed.fill_between(x, i-width, i+width, facecolor="#88d4c4", edgecolor=TEAL, lw=.9)
            signed.hlines(i, lo, hi, colors=INK, lw=1.6)
            signed.vlines([lo,hi], i-.073, i+.073, color=INK, lw=1.15)
            signed.scatter(mid, i, c="white", s=32, edgecolor=INK, zorder=5)
            signed.text(lo-.08, i-.16, f"{lo:.2f}", fontsize=10, ha="center", va="bottom",
                        color=TEAL, weight="bold")

            p05, q1, median, q3, p90, p95 = np.percentile(errors, [5,25,50,75,90,95])
            absolute.hlines(i, p05, p95, color=BLUE, lw=1.35)
            absolute.vlines([p05,p95], i-.1, i+.1, color=BLUE, lw=1.2)
            absolute.add_patch(plt.Rectangle((q1,i-.21), q3-q1, .42, fc="#b9d9f4",
                                             ec=BLUE, lw=1.35, zorder=3))
            absolute.vlines(median, i-.21, i+.21, color=INK, lw=1.6, zorder=4)
            absolute.text(p95, i-.15, f"{p95:.2f}", fontsize=10, ha="center", va="bottom",
                          color=BLUE, weight="bold")

            large = a[errors >= p90]
            stats.append(dict(lookback_minutes=10*lookback, horizon_minutes=10*h, n=len(a),
                              residual_p05=lo, residual_p50=mid, residual_p95=hi,
                              absolute_p05=p05, absolute_p25=q1, absolute_p50=median,
                              absolute_p75=q3, absolute_p90=p90, absolute_p95=p95,
                              overprediction_pct=100*(a < 0).mean(), large_n=len(large),
                              large_overprediction_n=(large < 0).sum(),
                              large_overprediction_pct=100*(large < 0).mean()))
    table(pd.DataFrame(stats), "error_quantiles_by_condition")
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
    grid = acf.groupby(["lookback", "horizon", "lag_minutes", "series"]).acf.mean().unstack("series")
    table(grid.reset_index(), "acf_grid")
    fig, axes = plt.subplots(4, 4, figsize=(12, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.13, right=.99, bottom=.10, top=.83, hspace=.18, wspace=.10)
    for i, lookback in enumerate(STEPS):
        for j, h in enumerate(STEPS):
            ax = axes[i, j]
            a = grid.loc[lookback, h].loc[10:120]
            lag = 10*h
            ax.axhline(0, color="#869daa", lw=1)
            ax.axvline(lag, color=MUTED, lw=1.3, ls=":")
            ax.plot(a.index, a.residual, color=BLUE, lw=1.9, label="Signed residual")
            ax.plot(a.index, a.absolute, color=ORANGE, lw=2, ls="--", label="Absolute error")
            # At the shortest horizon the two markers coincide.
            for x in sorted({10, lag}):
                value = a.loc[x, "absolute"]
                ax.plot(x, value, "o", ms=8, color=ORANGE,
                        mfc=ORANGE if x == lag else "white", mew=1.7,
                        label="Latest available error" if x == lag else "10 min lag")
                ax.annotate(f"{value:.2f}", (x, value), textcoords="offset points",
                            xytext=(-2 if x == 120 else 2, 7),
                            ha="right" if x == 120 else "left", color=ORANGE,
                            weight="bold", fontsize=12, bbox=dict(fc="white", ec="none", pad=.4))
            ax.set(xticks=[10, 30, 60, 90, 120], xlim=(5, 125), ylim=(-.23, 1.13),
                   yticks=[0, .3, .6, .9])
            ax.grid(axis="y")
            if i == 0:
                ax.set_title(LABELS[j]+" ahead", fontsize=14)
            if j == 0:
                ax.text(-.26, .5, LABELS[i], transform=ax.transAxes, va="center",
                        ha="right", weight="bold", fontsize=13)
    fig.text(.079, .847, "Input", ha="right", weight="bold", color=MUTED, fontsize=13)
    fig.text(.56, .028, "Time between forecasts (minutes)", ha="center", color=MUTED, fontsize=13)
    fig.legend(*axes[0,1].get_legend_handles_labels(), loc="upper center", frameon=False,
               ncols=4, columnspacing=1.3, handlelength=2, fontsize=12)
    fig.text(.56, .916, "Mean autocorrelation across four crop cycles", ha="center", color=MUTED)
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
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(4, 4, figsize=(12.5, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.108, right=.988, top=.865, bottom=.105, hspace=.18, wspace=.09)
    by_hour = hourly.set_index(["run", "horizon", "hour"]).mae.sort_index()
    for i, run in enumerate(["T1", "T2", "T3", "T4"]):
        for j, h in enumerate(STEPS):
            ax = axes[i, j]
            values = by_hour.loc[run, h]
            assert list(values.index) == list(range(24))
            peak = values.idxmax()
            ax.bar(values.index, values, width=.79,
                   color=[ORANGE if hour == peak else BLUE for hour in values.index])
            ax.set(ylim=(0, 11), xlim=(-.75, 23.75), xticks=[0, 6, 12, 18, 23], yticks=[0, 5, 10])
            ax.grid(axis="y", lw=.7)
            ax.text(.5, .87, f"{peak:02d}:00    {values.max():.2f}", transform=ax.transAxes,
                    ha="center", va="center", fontsize=13, weight="bold", color=ORANGE,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
            if i == 0:
                ax.set_title(LABELS[j]+" ahead", fontsize=15, pad=13)
            if j == 0:
                ax.text(-.235, .5, run, transform=ax.transAxes, weight="bold",
                        ha="center", va="center", fontsize=16)
    fig.text(.013, .48, "Mean absolute error (pp)", ha="center", va="center",
             rotation=90, color=MUTED, fontsize=13)
    fig.text(.55, .026, "Hour of observation (logger time)", ha="center", color=MUTED, fontsize=13)
    fig.legend(handles=[Patch(color=BLUE, label="Hourly MAE across four lookback windows"),
                        Patch(color=ORANGE, label="Peak hour and MAE (pp)")],
               loc="upper center", frameon=False, ncol=2, fontsize=13)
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
