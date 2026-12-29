"""Render the workflow from the T2 example and the full interval comparison."""
from matplotlib.patches import FancyBboxPatch, Rectangle
from make_figures import INK, BLUE, TEAL, ORANGE, MUTED, np, pd, plt, export


def example():
    day = pd.Timestamp("2022-04-20")
    issue = day + pd.Timedelta(hours=21)
    raw = pd.read_csv("data/raw/T2/low/04.20.2022.txt", usecols=[0, 10],
                      skipinitialspace=True, index_col=0, parse_dates=True).hum_upper
    raw = raw[(raw.index > issue - pd.Timedelta(hours=1)) & (raw.index <= issue)]
    raw = raw[~raw.index.duplicated() & raw.between(0, 100)].sort_index()
    bins = raw.resample("10min", closed="right", label="right")
    means = bins.mean().where(bins.count() >= 30)
    processed = pd.read_csv("data/T2_10min.csv", index_col=0, parse_dates=True)
    assert len(means) == 6 and means.notna().all()
    np.testing.assert_allclose(means, processed.loc[means.index, "hum_upper"])
    data = pd.read_csv("data/intervals/predictions.csv", parse_dates=["origin", "target_time"],
                       low_memory=False)
    rows = data.query('run == "T2" and lookback == 6 and horizon == 12 and seed <= 0')
    series = {name: g.set_index("target_time").sort_index() for name, g in rows.groupby("method")}
    y = series["Split CP"]
    assert y.loc[issue].origin == issue - pd.Timedelta(hours=2)
    assert y.loc[issue + pd.Timedelta(hours=2)].origin == issue
    for frame in series.values():
        np.testing.assert_allclose(frame.prediction, y.prediction)
    return issue, raw, means, series


def workflow():
    issue, raw, means, series = example()
    summary = pd.read_csv("results/interval_summary.csv", index_col="method")
    base = series["Split CP"]
    target = issue + pd.Timedelta(hours=2)
    now, future = base.loc[issue], base.loc[target]
    fig = plt.figure(figsize=(15, 9.75))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(780, 0))
    ax.axis("off")
    edge, light, arrow = "#cad9e1", "#f2f6f9", "#678496"

    def label(x, y, value, size=14, color=INK, bold=False, align="center"):
        ax.text(x, y, value, fontsize=size, ha=align, va="center", color=color,
                weight="bold" if bold else "normal", zorder=8)

    def card(x, y, w, h):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
                                   facecolor="white", edgecolor=edge, linewidth=1.3))

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none"))

    def line(x, y, u, v, color=edge, width=1.2, **kw):
        ax.plot([x, u], [y, v], color=color, lw=width, **kw)

    def connect(x, y, u, v):
        ax.annotate("", (u, v), (x, y), arrowprops=dict(arrowstyle="-|>", lw=1.6,
                    color=arrow, mutation_scale=15, shrinkA=0, shrinkB=0))

    label(10, 19, "T2    /    20 APR 2022", 14, TEAL, True, "left")
    label(1190, 19, "One hour of observations   •   Two hours ahead   •   ResCP seed 0",
          14, MUTED, False, "right")
    for i, title in enumerate(["Humidity records", "10-minute means", "SVR forecast", "Latest residual"]):
        x = 10 + i * 302
        card(x, 46, 274, 228)
        label(x+137, 71, title, 18, INK, True)
        line(x+15, 92, x+259, 92)
        rect(x+1, 209, 272, 58, light)
        if i < 2:
            connect(x+276, 160, x+299, 160)
    label(902, 160, "+", 19, MUTED, True)

    # Both panels show the same readings with identical time and RH scales.
    t = 1 + (raw.index - issue).total_seconds()/3600
    def height(values):
        return 170 - (values-raw.min()) * 60 / (raw.max()-raw.min())

    for x in (30, 332):
        for j in range(7):
            line(x+39*j, 105, x+39*j, 176, "#e0e9ef", 1)
        label(x, 190, "20:00", 13, MUTED, False, "left")
        label(x+234, 190, "21:00", 13, MUTED, False, "right")
    ax.plot(30+234*t, height(raw), color=BLUE, lw=1, alpha=.8)
    ax.scatter(332+234*t, height(raw), s=6, color="#bccfdb", lw=0)
    for j, v in enumerate(means):
        x = 332+39*j
        line(x, height(v), x+39, height(v), TEAL, 3)
        ax.scatter(x+39, height(v), s=35, color=TEAL, zorder=5)
    label(147, 225, "Upper RH sensor", 14, INK, True)
    label(147, 251, f"{len(raw)} valid readings", 14, MUTED)
    label(449, 225, "≥ 30 readings per bin", 14, INK, True)
    label(449, 251, "6 means retained", 14, MUTED)

    x = np.linspace(636, 706, 6)
    yy = 169-(means.to_numpy()-58)*16
    ax.plot(x, yy, "-o", color=TEAL, lw=2, ms=5)
    line(706, 136, 706, 175, arrow, ls=":")
    end_y = 169-(future.prediction-58)*16
    line(706, yy[-1], 874, end_y, BLUE, 1.6, ls="--")
    ax.scatter(874, end_y, marker="D", color=BLUE, s=60, zorder=4)
    label(678, 116, "6 inputs", 13, TEAL, True)
    label(706, 190, "21:00", 13, MUTED)
    label(874, 190, "23:00", 13, MUTED)
    label(751, 225, f"Forecast   {future.prediction:.2f}% RH", 14, BLUE, True)
    label(751, 251, "Issued at 21:00", 14, MUTED)

    for y, name, value, color in [(120, "Observed", now.observed, TEAL),
                                   (158, "Predicted", now.prediction, BLUE)]:
        label(934, y, name, 14, color, True, "left")
        label(1171, y, f"{value:.4f}%", 15, color, True, "right")
    line(934, 139, 1171, 139)
    label(1053, 190, "19:00 forecast for 21:00", 13, MUTED)
    label(1053, 225, f"Error   {now.residual:+.4f} pp", 14, INK, True)
    label(1053, 251, "Observed − predicted", 14, MUTED)

    line(1053, 274, 1053, 305, arrow, 1.6)
    connect(751, 274, 751, 291)
    line(198, 305, 358, 305, arrow, 1.6)
    line(842, 305, 1053, 305, arrow, 1.6)
    label(600, 305, "Same SVR forecasts   /   276 errors per interval", 15, INK, True)
    for mid in (198, 600, 1002):
        connect(mid, 305 if mid != 600 else 320, mid, 340)

    methods = [("Split CP", BLUE, "Fixed calibration sample"),
               ("Rolling CP", TEAL, "Latest errors, equal weights"),
               ("ResCP", ORANGE, "Similarity and recency weights")]
    for i, (name, color, note) in enumerate(methods):
        mid = 198+402*i
        card(mid-188, 343, 376, 258)
        label(mid, 372, name, 20, color, True)
        label(mid, 402, note, 14, MUTED)
        g = series[name].loc[target-pd.Timedelta(hours=1):target+pd.Timedelta(hours=1)]
        assert len(g) == 13
        xs = np.linspace(mid-130, mid+162, 13)
        def rh(v):
            return 550-(v-40)*4.4
        for tick in (40, 50, 60):
            yp = rh(tick)
            line(xs[0], yp, xs[-1], yp, "#dae4ea", 1)
            label(xs[0]-11, yp, f"{tick}", 12, MUTED, False, "right")
        ax.fill_between(xs, rh(g.lower), rh(g.upper), color=color, alpha=.21)
        for bound in (g.lower, g.upper):
            ax.plot(xs, rh(bound), lw=1.4, color=color)
        ax.plot(xs, rh(g.observed), "-o", color=INK, lw=2, ms=4)
        for k in (0, 6, 12):
            label(xs[k], 577, g.index[k].strftime("%H:%M"), 13, MUTED)
        connect(mid, 602, mid, 646)
    line(294, 624, 322, 624, INK, 2)
    label(334, 624, "Observed RH (%)", 14, INK, False, "left")
    rect(654, 617, 26, 14, "#b3c9d8")
    label(692, 624, "90% prediction interval", 14, MUTED, False, "left")
    card(10, 650, 1180, 120)
    label(600, 677, "Evaluation across 192 conditions   /   Target coverage 90%", 16, INK, True)
    for i, (name, color, _) in enumerate(methods):
        mid = 198+i*402
        if i:
            line(mid-201, 703, mid-201, 756)
        for j, (title, val) in enumerate(zip(["Coverage", "Width (pp)", "Winkler"],
                summary.loc[name, ["picp_pct", "mpiw", "winkler"]])):
            x = mid+(j-1)*123
            label(x, 713, title, 13, MUTED)
            label(x, 744, f"{val:.2f}"+("%" if not j else ""), 17, color, True)
    export(fig, "workflow")


if __name__ == "__main__":
    workflow()
