"""Create caption-free SVG tables and captioned English PDFs from study results."""
import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "tables"
RESULTS = ROOT / "results"
METHODS = ["Split CP", "Rolling CP", "ResCP"]
HORIZONS = [1, 3, 6, 12]
INK = "#172534"
WIDTH = 520


def draw(path, grid, widths, right, bold, caption=""):
    # Measure every line in points before allocating row heights.
    renderer = FigureCanvasAgg(Figure(dpi=72)).get_renderer()
    texts, rules = [], []
    y = 32 if caption else 5
    rules.append((y, 1.05))
    for i, row in enumerate(grid):
        if path.stem == "table09_night" and i > 1 and row[0] != grid[i-1][0]:
            rules.append((y, .3))
        x, entries, height = 14, [], 0
        for j, (value, w) in enumerate(zip(row, widths, strict=True)):
            content = str(value)
            size = 12
            strong = not i or (i-1, j) in bold
            prop = FontProperties(family="STIXGeneral", size=size, weight="bold" if strong else "normal")

            def measure(s):
                return renderer.get_text_width_height_descent(s, prop, False)[0]

            # Keep individual numbers and identifiers intact.
            while max(map(measure, content.split()), default=0) > w-12:
                size -= .25
                assert size >= 9, (path, content)
                prop.set_size(size)
            lines = []
            for paragraph in content.split("\n"):
                buf = ""
                for word in paragraph.split():
                    trial = (buf+" "+word).strip()
                    if buf and measure(trial) > w-12:
                        lines.append(buf)
                        buf = word
                    else:
                        buf = trial
                lines.append(buf)
            height = max(height, 15*len(lines)+(10 if not i else 7))
            entries.append((x+w-6 if j in right else x+6, lines, prop, j in right))
            x += w
        for x, lines, prop, numeric in entries:
            for k, line in enumerate(lines):
                texts.append((x, y+height/2+15*(k-(len(lines)-1)/2), line, prop, numeric))
        y += height
        if not i:
            rules.append((y, .55))
    rules.append((y, 1.05))
    h = y+(12 if caption else 5)
    fig = Figure(figsize=(WIDTH/72, h/72), facecolor="white")
    if caption:
        for x, text, weight in [(14, caption.split(". ", 1)[0]+".", "bold"),
                                (86 if "(" in caption.split(". ", 1)[0] else 71, caption.split(". ", 1)[1], "normal")]:
            fig.text(x/WIDTH, 1-16/h, text, va="center", family="STIXGeneral",
                     weight=weight, size=13, color=INK)
    for y, stroke in rules:
        fig.add_artist(Line2D([14/WIDTH, 1-14/WIDTH], [1-y/h]*2,
                              transform=fig.transFigure, color=INK, lw=stroke))
    for x, y, value, prop, numeric in texts:
        fig.text(x/WIDTH, 1-y/h, value, fontproperties=prop,
                 va="center", ha="right" if numeric else "left", color=INK)
    metadata = {"Title": caption, "Author": "SeungMin Lee"} if caption else {}
    fig.savefig(path, metadata=metadata)
    if not caption:
        svg = path.read_text(encoding="utf8")
        path.write_bytes("".join(x.rstrip()+"\n" for x in svg.splitlines()).encode())


def table(n, slug, title, labels, rows, widths, right=(), bold=(), csv=False, part=""):
    name = f"table{n:02d}_{slug}"
    number = f"{n}({part})" if part else str(n)
    assert sum(widths) == WIDTH-28, name
    grid = [labels.split("|"), *rows]
    draw(OUT/(name+".pdf"), grid, widths, right, bold, f"Table {number}. {title}")
    draw(OUT/(name+".svg"), grid, widths, right, bold)
    if csv:
        columns = [str(v).replace("\n", " ") for v in grid[0]]
        data = [[str(v).replace("\n", " ").replace("−", "-") for v in row]
                for row in rows]
        pd.DataFrame(data, columns=columns).to_csv(OUT/(name+".csv"), index=False)


def setup():
    table(1, "calibration", "Calibration strategies for conformal prediction",
          "Method|Calibration strategy", [
              ["Split CP", "Fixes the interval width using errors from the calibration period."],
              ["Rolling CP", "Gives equal weight to the most recent forecast errors."],
              ["ResCP", "Weights past residuals by reservoir state similarity and recency."],
          ], [102, 390])
    windows = pd.read_csv(ROOT/"reports/windows.csv", parse_dates=["start", "last_target"])
    counts = windows.pivot(index="run", columns="split", values="samples")[["train", "cal", "test"]]
    assert len(counts) == 4 and counts.nunique().eq(1).all() and not counts.isna().any().any()
    ends = (windows.last_target-windows.start).dt.days
    assert ends.groupby(windows.split).nunique().eq(1).all()
    days = ends.groupby(windows.split).first().loc[counts.columns]
    days = days.diff().fillna(days).astype(int)
    df = pd.DataFrame({"days_per_cycle": days, "samples_per_cycle": counts.iloc[0],
                       "samples_all_cycles": counts.sum()})
    df.loc["total"] = df.sum()
    df.to_csv(OUT/"table02_data_split.csv", index_label="split")
    rows = [[name, *(f"{v:,}" for v in values)] for name, values in
            zip(["Training", "Calibration", "Evaluation", "Total"], df.values, strict=True)]
    table(2, "data_split", "Data allocation across four crop cycles",
          "Subset|Days per cycle|Samples per cycle|All cycles combined",
          rows, [94, 112, 138, 148], [1, 2, 3], {(3, j) for j in range(4)})
    # Count disjoint roles within the four-day training pool, using the same
    # forecast origins and two-hour cutoff as validate_models.py.
    splits = []
    for run in counts.index:
        data = pd.read_csv(ROOT/f"data/windows/{run}_train.csv", parse_dates=["origin", "target_time_12"])
        start = data.origin.min().normalize()
        assert len(data) == counts.loc[run, "train"]
        parts = []
        for day in (3, 4):
            cut = start + pd.Timedelta(days=day-1)
            end = cut + pd.Timedelta(days=1)
            fit = data.target_time_12 <= cut
            valid = (data.origin > cut) & (data.target_time_12 <= end)
            boundary = (data.origin <= cut) & (data.target_time_12 > cut)
            later = data.target_time_12 > end
            assert (sum(mask.astype(int) for mask in (fit, valid, boundary, later)) == 1).all()
            parts.append(tuple(int(mask.sum()) for mask in (fit, valid, boundary, later)))
        splits.append(parts)
    assert all(parts == splits[0] for parts in splits)
    a, b = splits[0]
    n = int(counts.train.iloc[0])
    table(3, "validation", "Allocation of the training samples reported in Table 2",
          "Sample use|Fold 1|Fold 2|Final fit", [
              ["Training", f"Days 1–2: {a[0]}", f"Days 1–3: {b[0]}", f"Days 1–4: {n}"],
              ["Validation", f"Day 3: {a[1]}", f"Day 4: {b[1]}", 0],
              ["Excluded boundary samples", a[2], b[2], 0],
              ["After validation", a[3], b[3], 0],
              ["Total per cycle (Table 2)", n, n, n],
              ["Total across four cycles", n*4, n*4, n*4],
          ], [156, 111, 111, 114], [1,2,3], {(i,j) for i in [4,5] for j in range(4)}, csv=True, part="a")
    table(3, "hyperparameters", "Candidate model hyperparameters and input standardization",
          "Model|Standardized inputs|Hyperparameters", [
              ["Ridge", "Yes", "alpha=1.0"],
              ["KNN", "No", "n_neighbors=10, weights=distance"],
              ["SVR", "Yes", "kernel=rbf, C=10, epsilon=0.1, gamma=scale,\ntol=0.001, max_iter=-1"],
              ["ExtraTrees", "No", "n_estimators=80, min_samples_leaf=3,\nrandom_state=23"],
              ["LightGBM", "No", "n_estimators=80, learning_rate=0.05, num_leaves=7,\nmin_child_samples=15, random_state=23"],
          ], [82, 123, 287], csv=True, part="b")
    table(4, "settings", "Experimental settings for relative humidity forecasting",
          "Parameter|Setting", [
              ["Forecasting model", "SVR"],
              ["Input", "Relative humidity over the past 10, 30, 60 or 120 minutes"],
              ["Forecast horizon", "10, 30, 60 or 120 minutes ahead"],
              ["Target", "Mean relative humidity over the 10 minutes ending at the target time"],
              ["Methods", ", ".join(METHODS)],
              ["Target coverage", "90%"],
              ["Metrics", "PICP, MPIW, Winkler score"],
          ], [127, 365], csv=True)
    table(5, "metrics", "Evaluation criteria for prediction intervals",
          "Metric|Interpretation", [
              ["PICP", "Closer to the 90% target is better."],
              ["MPIW", "Narrower intervals at similar coverage are better."],
              ["Winkler score", "Lower mean score is better (width + 20 × distance outside)."],
          ], [126, 366])
    table(6, "calibration_settings", "Parameter settings by calibration method",
          "Parameter|Split CP|Rolling CP|ResCP", [
              ["Target coverage", "90%", "90%", "90%"],
              ["Calibration sample size", 276, 276, 276],
              ["Calibration data", "Absolute errors", "Absolute errors", "Signed residuals"],
              ["Test-time updates", "Fixed", "Latest 276", "Latest 276"],
              ["Weighting", "Uniform", "Uniform", "Similarity and recency"],
              ["Runs per condition", 1, 1, 5],
              ["Reservoir size", "—", "—", 512],
              ["Connectivity", "—", "—", "20%"],
              ["Activation function", "—", "—", "tanh"],
              ["Spectral radius", "—", "—", "0.9"],
              ["Leak rate", "—", "—", "0.8"],
              ["Input scaling", "—", "—", "0.25"],
              ["Temperature", "—", "—", "0.3"],
          ], [136, 101, 114, 141], csv=True)


def read(name):
    return pd.read_csv(RESULTS / "diagnostics" / (name+".csv"))


def pct(v):
    return f"{v:.2f}%"


def coverage(frame):
    return [pct(frame.loc[m, "picp_pct"]) for m in METHODS]


def comparisons():
    acf = pd.read_csv(RESULTS/"acf_grid.csv")
    rows = []
    for h, label in zip(HORIZONS, ["10 min", "30 min", "1 h", "2 h"]):
        row = [label]
        for lag in (10, h*10):
            values = acf.loc[(acf.horizon == h) & (acf.lag_minutes == lag), "absolute"]
            assert len(values) == 4 and values.notna().all()
            row.append(f"{values.min():.2f}–{values.max():.2f}")
        rows.append(row)
    table(7, "acf", "Absolute error autocorrelation by forecast horizon",
          "Forecast horizon|10-minute lag|Latest available error",
          rows, [123, 146, 223], [1, 2], csv=True)


    data = pd.read_csv(RESULTS/"interval_summary.csv", index_col="method")
    data = data.loc[METHODS, ["picp_pct", "mpiw", "winkler"]]
    criteria = data.copy()
    criteria.picp_pct = (criteria.picp_pct-90).abs()
    bold = {(i, j+1) for j, col in enumerate(criteria)
            for i, v in enumerate(criteria[col]) if v == criteria[col].min()}
    rows = [(m, f"{c:.2f}", f"{w:.3f}", f"{s:.3f}") for m, c, w, s in data.itertuples()]
    table(8, "performance", "Overall performance of the three calibration methods",
          "Method|PICP (%)|MPIW (pp)|Winkler score",
          rows, [102, 112, 130, 148], [1, 2, 3], bold)

    time = pd.read_csv(RESULTS/"interval_by_time.csv")
    time = time.query('scope == "all"').set_index(["horizon", "method", "period"]).sort_index()
    rows = []
    for h, label in zip(HORIZONS, ["10 min", "30 min", "1 h", "2 h"]):
        for m in METHODS:
            a, b = time.loc[(h, m, "23:00-23:59")], time.loc[(h, m, "other")]
            assert a.target_count + b.target_count == 1104
            rows.append([label, m, pct(a.picp_pct), pct(b.picp_pct), f"{a.mpiw:.3f}", f"{b.mpiw:.3f}"])
    table(9, "night", "Coverage and mean interval width by forecast horizon and observation time",
          "Horizon|Method|Coverage\n23:00–23:59|Coverage\nOther hours|"
          "Width (pp)\n23:00–23:59|Width (pp)\nOther hours",
          rows, [64, 84, 86, 86, 86, 86], [2, 3, 4, 5], csv=True)

    by_method = "|Split CP|Rolling CP|ResCP"
    change = read("direction").set_index(["change", "method"])
    rows = [[label, *coverage(change.loc[key])] for key, label in
            [("fall", "Fall"), ("rise", "Rise"), ("other", "Other")]]
    table(10, "changes", "Coverage by humidity change over 30 minutes",
          "Humidity change"+by_method, rows, [150, 110, 122, 110], [1, 2, 3], csv=True)

    scales = read("scale_check").groupby("run")[["cal_radius", "test_radius"]].mean()
    switch = read("rolling_switch").groupby("run")[["gained", "lost"]].sum()
    trial = read("trials").set_index(["run", "method"])
    rows = []
    for run, a, b in scales.itertuples():
        g = switch.loc[run]
        rows.append([run, f"{a:.2f} → {b:.2f}", *coverage(trial.loc[run]),
                     f"{g.gained} / {g.lost}"])
    table(11, "cycles", "Mean 250th absolute error, coverage and changes from Split to Rolling CP",
          "Cycle|250th error (pp)\nCalibration → test"+by_method+
          "|Gained / lost", rows, [46, 139, 63, 78, 62, 104], [1, 2, 3, 4, 5], csv=True)

    looks = read("matched_lookback").set_index(["method", "lookback"])
    times = ["10 min", "30 min", "1 h", "2 h"]
    rows = [[m]+[pct(looks.loc[(m, t), "picp_pct"]) for t in HORIZONS] for m in METHODS]
    table(12, "lookback", "Coverage by lookback window at matched observation times",
          "Method|"+"|".join(times), rows, [112, 95, 95, 95, 95], [1, 2, 3, 4], csv=True)

    horizons = read("matched_horizon").set_index(["horizon", "method"])
    rows = []
    for h, t in zip(HORIZONS, times):
        d = horizons.loc[h]
        rows.append([t, *coverage(d), d.winkler.idxmin(), f"{d.winkler.min():.2f}"])
    table(13, "horizons", "Coverage and lowest Winkler score by forecast horizon",
          "Horizon"+by_method+"|Best method|Min. score",
          rows, [74, 74, 95, 74, 100, 75], [1, 2, 3, 4, 5], csv=True)

    feedback = read("feedback").query("horizon == 1").set_index(["method", "timing"])
    rows = []
    for m in METHODS:
        a, b = feedback.loc[m, "observed"], feedback.loc[m, "wait_120min"]
        rows.append([m, f"{pct(a.picp_pct)} → {pct(b.picp_pct)}",
                     f"{a.mpiw:.2f} → {b.mpiw:.2f}", f"{a.winkler:.2f} → {b.winkler:.2f}"])
    table(14, "feedback", "Ten-minute forecasts with standard and delayed feedback",
          "Method|Coverage\nStandard → delayed|Width (pp)\nStandard → delayed|Winkler score\nStandard → delayed",
          rows, [88, 149, 130, 125], [1, 2, 3], csv=True)

    widths = read("response").query("horizon == 12").set_index(["method", "minutes"])
    rows = [[m]+[f"{widths.loc[(m, t), 'width']:.2f}" for t in [-10, 0, 30, 60, 120]]
            for m in METHODS]
    table(15, "response", "Mean two-hour interval width (pp) relative to detection of a humidity drop",
          "Method|−10 min|At detection|+30 min|+1 h|+2 h",
          rows, [97, 78, 96, 77, 72, 72], [1, 2, 3, 4, 5], csv=True)

    phases = read("phase").set_index(["phase", "method"])
    rows = []
    for key, phase in [("low", "Before"), ("rebound", "After")]:
        for m in METHODS:
            v = phases.loc[key, m]
            tag = f" ({int(v.targets)})"
            rows.append([phase+tag, m, pct(v.picp_pct),
                         pct(v.below_pct), pct(v.above_pct),
                         f"{v.lower_margin:.2f} / {v.upper_margin:.2f}"])
    table(16, "rebound", "Coverage, directional misses and margins before and after rebound",
          "Phase (n)|Method|Coverage|Below|Above|Lower / upper\nmargin (pp)",
          rows, [82, 79, 70, 68, 65, 128], [2, 3, 4, 5], csv=True)

    example = read("example").set_index(["target_clock", "method"])
    rows = []
    for t in ["23:00", "23:30"]:
        v = example.loc[t]
        e = v.residual.iloc[0]
        side, col = ("Lower", "lower_margin") if e < 0 else ("Upper", "upper_margin")
        rows.append([t, f"{e:+.2f}", f"{v.previous_day_residual.iloc[0]:+.2f}",
                     side, *[f"{v.loc[m,col]:.2f}" for m in METHODS]])
    table(17, "example", "T2 residuals and distances to the relevant interval bound (pp)",
          "Time|Residual|Prior day|Bound"+by_method,
          rows, [64, 65, 75, 60, 72, 86, 70], [1, 2, 4, 5, 6], csv=True)

    ab = read("component").query('scope == "rebound"').set_index("method")
    options = [(m, m) for m in METHODS]+[
        ("no_similarity", "Remove similarity weights"),
        ("no_recency", "Remove recency weights"),
        ("uniform", "Use uniform weights"),
        ("weighted_CDF", "Use weighted quantiles without resampling"),
        ("same_draws_equal_tails", "Use equal 5% tails on the same sample"),
        ("same_width_center_SVR", "Keep width and center on the SVR forecast"),
        ("same_center_rolling_width", "Keep center and use the Rolling CP width"),
        ("same_draws_symmetric", "Use absolute errors from the same sample")]
    rows = [[label, pct(ab.loc[key].picp_pct), f"{ab.loc[key].mpiw:.2f}",
             f"{ab.loc[key].winkler:.2f}"] for key, label in options]
    table(18, "variants", "Post-rebound performance of the original methods and ResCP variants",
          "Method or variant|Coverage|Width (pp)|Winkler",
          rows, [261, 80, 80, 71], [1, 2, 3], csv=True)

    repeat = read("repeat_periods").query('horizon == 12 and scope != "all"')
    rows = []
    for start, group in repeat.groupby("start"):
        date = pd.Timestamp(start)+pd.Timedelta(days=6)
        dates = f"{date:%b} {date.day}–{date.day+1}"
        for key, text in [("night", "23:00–23:59"), ("other", "Other hours")]:
            rows.append([dates, text, *coverage(group[group.scope == key].set_index("method"))])
    table(19, "replication", "Two-hour coverage in additional T3 evaluation periods",
          "Test dates (2022)|Target time"+by_method, rows,
          [120, 112, 80, 98, 82], [2, 3, 4], csv=True)

    low = phases.loc["low"]
    assert low.below_pct.eq(100).all()
    rows = [
        ["Overall coverage", *coverage(data)],
        ["Overall mean width (pp)", *[f"{v:.2f}" for v in data.mpiw]],
        ["Mean distance below lower bound before rebound (pp)",
         *[f"{low.loc[m, 'penalty']/20:.2f}" for m in METHODS]],
        ["Upper misses after rebound",
         *[pct(phases.loc[('rebound', m), 'above_pct']) for m in METHODS]]]
    table(20, "summary", "Overall performance and directional misses around rebound",
          "Metric"+by_method, rows, [245, 79, 94, 74], [1, 2, 3], csv=True)


def reference():
    files = [
        ("interval_summary.csv", "Overall results by method"),
        ("interval_conditions.csv", "Results for 192 conditions"),
        ("interval_runs.csv", "All 448 runs including seed replicates"),
        ("interval_horizons.csv", "Results by forecast horizon"),
        ("interval_grid.csv", "Method means by lookback and horizon"),
        ("interval_trials.csv", "Means by crop cycle"),
        ("rescp_seeds.csv", "ResCP means by seed"),
        ("rescp_pairs.csv", "Paired comparison counts by metric"),
        ("interval_night_trials.csv", "Two-hour forecasts in the 23:00 hour by cycle"),
        ("interval_by_time.csv", "The 23:00 hour versus all other hours"),
        ("data/intervals/predictions.csv", "Intervals, miss directions, effective sample sizes and maximum weights"),
        ("data/intervals/*.npz", "States, similarities, weights and draws by seed"),
        ("data/validation.csv", "Validation results for model selection"),
        ("data/svr_residuals.csv", "Forecasts, observations and errors by time"),
        ("model_selection.csv", "MAE, RMSE and win counts by model"),
        ("svr_metrics.csv", "Calibration and test results for 64 conditions"),
        ("input_horizon.csv", "Errors by lookback and horizon"),
        ("error_direction.csv", "Frequency of overprediction"),
        ("error_quantiles.csv", "Residual and absolute error distributions"),
        ("acf_by_condition.csv", "Autocorrelation for each of 64 conditions"),
        ("hourly_errors.csv", "Hourly errors and large misses across all lookbacks"),
        ("acf_grid.csv", "Autocorrelation by lookback and horizon"),
        ("acf_mean.csv", "Mean autocorrelation by horizon"),
    ]
    table(21, "files", "Index of experimental results", "File|Contents", files, [168, 324])
    table(22, "licenses", "Licenses for code and research materials",
          "Material|License", [
              ["Original Python code", "MIT"],
              ["Original documentation, figures and analysis results", "CC BY 4.0"],
          ], [350, 142])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with mpl.rc_context({"pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "indoor-tables"}):
        setup()
        comparisons()
        reference()
