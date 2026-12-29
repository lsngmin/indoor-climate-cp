"""Study design. Miniature traces and weights are schematic, not test results."""
from matplotlib.patches import Rectangle
from make_figures import INK, BLUE, TEAL, ORANGE, MUTED, np, plt, export


def workflow():
    fig = plt.figure(figsize=(15, 7.65))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(612, 0))
    ax.axis("off")
    edge, arrow = "#acbac4", "#475966"

    def label(x, y, value, size=14, color=INK, bold=False, align="center"):
        ax.text(x, y, value, fontsize=size, ha=align, va="center", color=color,
                family="STIXGeneral", math_fontfamily="stix",
                weight="bold" if bold else "normal", zorder=8)

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none"))

    def line(x, y, u, v, color=edge, width=0.95, **kw):
        ax.plot([x, u], [y, v], color=color, lw=width, **kw)

    def connect(x, y, u, v):
        ax.annotate("", (u, v), (x, y), arrowprops=dict(arrowstyle="-|>", lw=1.3,
                    color=arrow, mutation_scale=13, shrinkA=0, shrinkB=0))


    stages = [
        ("Humidity records", "Four crop cycles", "Upper RH sensor"),
        ("Preprocessing", "10-minute means", "≥ 30 readings per bin"),
        ("SVR forecast", "Past humidity only", "10, 30, 60 or 120 min ahead"),
        ("Residuals", r"$e_t = y_t - \hat{y}_{t\mid t-h}$", "After observing the target"),
    ]
    for i, (title, note, detail) in enumerate(stages):
        x = 10 + i*302
        line(x, 8, x+274, 8, INK, 1.6)
        label(x+137, 34, title, 21, INK, True)
        line(x, 54, x+274, 54)
        label(x+137, 157, note, 18)
        label(x+137, 183, detail, 16, MUTED)
        line(x, 205, x+274, 205)
        if i < 3:
            connect(x+276, 108, x+299, 108)

    # The same signal before and after aggregation.
    x = np.arange(60)
    y = 99 - 19*np.sin(x/6) + 8*np.sin(1.7*x) + 4*np.cos(2.4*x)
    ax.plot(29+4*x, y, lw=1.3, color=BLUE)
    ax.scatter(331+4*x, y, color="#a3baca", s=10, lw=0)
    for j, v in enumerate(y.reshape(6, 10).mean(axis=1)):
        start = 331 + j*40
        line(start, v, start+36, v, TEAL, 3)
        ax.scatter(start+36, v, s=34, color=TEAL, zorder=5)

    inputs = [112, 102, 110, 88, 96, 86]
    ax.plot(np.linspace(635, 756, 6), inputs, "-o", color=TEAL, lw=2.2)
    line(756, 66, 756, 133, arrow, ls=":")
    line(756, 86, 856, 110, BLUE, 1.8, ls="--")
    ax.scatter(856, 110, marker="D", color=BLUE, s=65)
    label(817, 78, "Forecast", 16, BLUE)
    # Signed errors relative to the zero line.
    line(938, 100, 1168, 100, arrow)
    for j, err in enumerate([11, 19, -10, -20, 8, -12, 26, 15, -28, -16, 10, 17]):
        pos = 948 + j*19
        line(pos, 100, pos, 100-err, TEAL if err>0 else ORANGE, 5)

    # All three calibrators receive the same point forecasts.
    line(1053, 205, 1053, 238, arrow, 1.2)
    line(198, 238, 391, 238, arrow, 1.2)
    line(809, 238, 1053, 238, arrow, 1.2)
    label(600, 238, "Calibration of shared SVR forecasts", 20, INK, True)
    for mid in (198, 600, 1002):
        connect(mid, 238 if mid != 600 else 255, mid, 273)

    # Schematic weights on a common time axis, normalized within each method.
    methods = [
        ("Split CP", BLUE, [1]*7+[0]*5),
        ("Rolling CP", TEAL, [0]*5+[1]*7),
        ("ResCP", ORANGE, [0]*5+[.18, .35, .26, .7, .63, 1, .82]),
    ]
    for i, (name, color, weights) in enumerate(methods):
        mid = 198+i*402
        label(mid, 295, name, 23, INK, True)
        if i:
            line(mid-201, 288, mid-201, 434)
        for j, weight in enumerate(np.array(weights)/sum(weights)):
            x = mid-143+j*26
            if weight:
                rect(x-8, 396-305*weight, 16, 305*weight, color)
            else:
                ax.scatter(x, 396, s=26, facecolor="white", edgecolor=arrow, zorder=5)
        connect(mid-165, 396, mid+166, 396)
        connect(mid-165, 396, mid-165, 314)
        label(mid-145, 423, "Older", 16, MUTED, False, "left")
        label(mid+145, 423, "Newer", 16, MUTED, False, "right")
        label(mid, 423, "Residuals", 16, MUTED)
        ax.text(mid-182, 355, "Weight", ha="center", va="center", rotation=90,
                fontsize=15, family="STIXGeneral", color=MUTED)
        line(mid, 441, mid, 460, arrow, 1.2)
    line(198, 460, 1002, 460, arrow, 1.2)
    connect(600, 460, 600, 482)
    line(10, 488, 1190, 488, INK, 1.6)
    label(600, 513, "4 crop cycles × 4 lookback windows × 4 forecast horizons × 3 methods = 192 conditions",
          18, INK, True)
    line(10, 536, 1190, 536)
    metrics = [("Interval coverage (PICP)", "Target of 90%"),
               ("Mean interval width (MPIW)", "Percentage points"),
               ("Winkler score", "Width and miscoverage penalty")]
    for i, (title, note) in enumerate(metrics):
        mid = 198+402*i
        label(mid, 560, title, 18, INK, True)
        label(mid, 585, note, 16, MUTED)
    line(10, 606, 1190, 606, INK, 1.6)
    export(fig, "fig01_workflow")


if __name__ == "__main__":
    workflow()
