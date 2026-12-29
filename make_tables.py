"""Build the English table proofs after make_windows.py and run_intervals.py."""
import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
import matplotlib as mpl
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "tables"
METHODS = ["Split CP", "Rolling CP", "ResCP"]
INK = "#172534"
WIDTH = 504


def render(number, slug, title, headers, rows, anchors, bold=()):
    """Render a tightly cropped single-page PDF. Coordinates are in points."""
    bottom = 61 + 22 * len(rows)
    height = bottom + 12
    fig = Figure(figsize=(WIDTH / 72, height / 72), facecolor="white")

    def text(x, y, value, size=12, emphasis=False, align="left", color=INK):
        fig.text(x / WIDTH, 1-y / height, value, va="center", ha=align, color=color,
                 fontsize=size, family="STIXGeneral", weight="bold" if emphasis else "normal")

    def rule(y, weight):
        fig.add_artist(Line2D([16 / WIDTH, 1-16 / WIDTH], [1-y / height]*2,
                              transform=fig.transFigure, color=INK, lw=weight))

    text(16, 17, f"Table {number}.", 13, True)
    text(68, 17, title, 13)
    rule(33, 1.05)
    rule(59, .55)
    rule(bottom, 1.05)
    for j, ((x, align), header) in enumerate(zip(anchors, headers, strict=True)):
        text(x, 46, header, 11.5, True, align)
        for i, row in enumerate(rows):
            text(x, 71+22*i, row[j], 12, (i, j) in bold, align)
    fig.savefig(OUT / f"table{number:02d}_{slug}.pdf",
                metadata={"Title": f"Table {number}. {title}", "Author": "SeungMin Lee"})


def calibration():
    rows = [
        ("Split CP", "Fixes the interval width using errors from the calibration period."),
        ("Rolling CP", "Gives equal weight to the most recent forecast errors."),
        ("ResCP", "Weights past residuals by reservoir state similarity and recency."),
    ]
    render(1, "calibration", "Calibration strategies for conformal prediction",
           ["Method", "Calibration strategy"], rows, [(22, "left"), (126, "left")])


def data_split():
    windows = pd.read_csv(ROOT / "reports/windows.csv", parse_dates=["start", "last_target"])
    counts = windows.pivot(index="run", columns="split", values="samples")[["train", "cal", "test"]]
    assert len(counts) == 4 and counts.nunique().eq(1).all() and not counts.isna().any().any()
    ends = (windows.last_target-windows.start).dt.days
    assert ends.groupby(windows.split).nunique().eq(1).all()
    days = ends.groupby(windows.split).first().loc[counts.columns]
    days = days.diff().fillna(days).astype(int)
    df = pd.DataFrame({"days_per_cycle": days, "samples_per_cycle": counts.iloc[0],
                       "samples_all_cycles": counts.sum()})
    df.loc["total"] = df.sum()
    df.to_csv(OUT / "table02_data_split.csv", index_label="split")
    rows = [[name, *(f"{v:,}" for v in values)] for name, values in
            zip(["Training", "Calibration", "Evaluation", "Total"], df.values, strict=True)]
    render(2, "data_split", "Data allocation across four crop cycles",
           ["Subset", "Days per cycle", "Samples per cycle", "All cycles combined"],
           rows, [(22, "left"), (194, "right"), (330, "right"), (481, "right")],
           {(3, j) for j in range(4)})


def performance():
    data = pd.read_csv(ROOT / "results/interval_summary.csv", index_col="method")
    data = data.loc[METHODS, ["picp_pct", "mpiw", "winkler"]]
    criteria = data.copy()
    criteria.picp_pct = (criteria.picp_pct-90).abs()
    bold = {(i, j+1) for j, col in enumerate(criteria)
            for i, v in enumerate(criteria[col]) if v == criteria[col].min()}
    rows = [(m, f"{c:.2f}", f"{w:.3f}", f"{s:.3f}") for m, c, w, s in data.itertuples()]
    render(7, "performance", "Overall performance of the three calibration methods",
           ["Method", "PICP (%)", "MPIW (pp)", "Winkler score"], rows,
           [(22, "left"), (212, "right"), (342, "right"), (481, "right")],
           bold)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with mpl.rc_context({"pdf.fonttype": 42}):
        calibration()
        data_split()
        performance()
