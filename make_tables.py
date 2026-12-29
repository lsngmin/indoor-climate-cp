"""Create caption-free SVG tables and captioned English PDFs from study results."""
import os
import re
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "tables"
RESULTS = ROOT / "results"
METHODS = ["Split CP", "Rolling CP", "ResCP"]
HORIZONS = [1, 3, 6, 12]
INK = "#172534"
WIDTH = 520
KOREAN = next((f for f in ("Malgun Gothic", "AppleGothic", "Noto Sans CJK KR",
                            "Noto Sans KR", "NanumGothic", "Noto Sans CJK JP")
               if f in {x.name for x in fontManager.ttflist}), None)


def local(value, ko):
    """Bilingual labels use English~Korean. Numeric cells are shared."""
    parts = str(value).split("~")
    return parts[-1 if ko else 0]


def draw(path, grid, widths, right, bold, caption="", ko=False):
    if ko and not KOREAN:
        raise RuntimeError("Install Malgun Gothic or Noto Sans KR to render Korean tables.")
    # Measure every line in points before allocating row heights.
    renderer = FigureCanvasAgg(Figure(dpi=72)).get_renderer()
    texts, rules = [], []
    y = 32 if caption else 5
    rules.append((y, 1.05))
    for i, row in enumerate(grid):
        if path.stem.split(".")[0] == "table09_night" and i > 1 and row[0] != grid[i-1][0]:
            rules.append((y, .3))
        x, entries, height = 14, [], 0
        for j, (value, w) in enumerate(zip(row, widths, strict=True)):
            content = local(value, ko)
            size = 11 if ko else 12
            family = KOREAN if ko and re.search("[가-힣]", content) else "STIXGeneral"
            strong = not i or (i-1, j) in bold
            prop = FontProperties(family=family, size=size, weight="bold" if strong else "normal")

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
    for lang in ("", ".ko"):
        draw(OUT/(name+lang+".svg"), grid, widths, right, bold, ko=bool(lang))
    if csv:
        columns = [local(v, False).replace("\n", " ") for v in grid[0]]
        data = [[local(v, False).replace("\n", " ").replace("−", "-") for v in row]
                for row in rows]
        pd.DataFrame(data, columns=columns).to_csv(OUT/(name+".csv"), index=False)


def setup():
    table(1, "calibration", "Calibration strategies for conformal prediction",
          "Method~방법|Calibration strategy~보정 방식", [
              ["Split CP", "Fixes the interval width using errors from the calibration period.~보정 기간에 정한 구간 폭을 그대로 사용합니다."],
              ["Rolling CP", "Gives equal weight to the most recent forecast errors.~최근 예측 오차에 같은 가중치를 부여합니다."],
              ["ResCP", "Weights past residuals by reservoir state similarity and recency.~오차의 흐름이 최근과 비슷했던 시점의 잔차에 더 큰 가중치를 부여합니다."],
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
            zip(["Training~학습", "Calibration~보정", "Evaluation~평가", "Total~합계"], df.values, strict=True)]
    table(2, "data_split", "Data allocation across four crop cycles",
          "Subset~용도|Days per cycle~주기당 일수|Samples per cycle~주기당 표본 수|All cycles combined~네 주기 표본 수 합계",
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
          "Sample use~표본 구성|Fold 1|Fold 2|Final fit~최종 학습", [
              ["Training~학습", f"Days 1–2: {a[0]}~1–2일차 {a[0]}", f"Days 1–3: {b[0]}~1–3일차 {b[0]}", f"Days 1–4: {n}~1–4일차 {n}"],
              ["Validation~검증", f"Day 3: {a[1]}~3일차 {a[1]}", f"Day 4: {b[1]}~4일차 {b[1]}", 0],
              ["Excluded boundary samples~검증일과 겹쳐 제외한 표본", a[2], b[2], 0],
              ["After validation~검증일 이후에 관측", a[3], b[3], 0],
              ["Total per cycle (Table 2)~주기별 합계 Table 2", n, n, n],
              ["Total across four cycles~네 주기 합계", n*4, n*4, n*4],
          ], [156, 111, 111, 114], [1,2,3], {(i,j) for i in [4,5] for j in range(4)}, csv=True, part="a")
    table(3, "hyperparameters", "Candidate model hyperparameters and input standardization",
          "Model~모델|Standardized inputs~입력 표준화|Hyperparameters~주요 하이퍼파라미터", [
              ["Ridge", "Yes~적용", "alpha=1.0"],
              ["KNN", "No~미적용", "n_neighbors=10, weights=distance"],
              ["SVR", "Yes~적용", "kernel=rbf, C=10, epsilon=0.1, gamma=scale,\ntol=0.001, max_iter=-1"],
              ["ExtraTrees", "No~미적용", "n_estimators=80, min_samples_leaf=3,\nrandom_state=23"],
              ["LightGBM", "No~미적용", "n_estimators=80, learning_rate=0.05, num_leaves=7,\nmin_child_samples=15, random_state=23"],
          ], [82, 123, 287], csv=True, part="b")
    table(4, "settings", "Experimental settings for relative humidity forecasting",
          "Parameter~항목|Setting~설정", [
              ["Forecasting model~예측 모델", "SVR"],
              ["Input~입력 데이터", "Relative humidity over the past 10, 30, 60 or 120 minutes~최근 10분, 30분, 1시간 또는 2시간의 상대습도"],
              ["Forecast horizon~예측 시간", "10, 30, 60 or 120 minutes ahead~10분 후, 30분 후, 1시간 후 또는 2시간 후"],
              ["Target~예측 대상", "Mean relative humidity over the 10 minutes ending at the target time~예측 대상 시각까지 직전 10분간의 평균 상대습도"],
              ["Methods~비교 방법", ", ".join(METHODS)],
              ["Target coverage~목표 포함률", "90%"],
              ["Metrics~평가 지표", "PICP, MPIW, Winkler score"],
          ], [127, 365], csv=True)
    table(5, "metrics", "Evaluation criteria for prediction intervals",
          "Metric~평가 지표|Interpretation~평가 기준", [
              ["PICP~포함률 PICP", "Closer to the 90% target is better.~목표 포함률 90%에 가까울수록 좋음"],
              ["MPIW~평균 구간 폭 MPIW", "Narrower intervals at similar coverage are better.~포함률이 비슷할 때 구간 폭이 좁을수록 좋음"],
              ["Winkler score~Winkler 점수", "Lower mean score is better (width + 20 × distance outside).~구간 폭과 이탈 거리를 반영한 평균 점수가 낮을수록 좋음"],
          ], [126, 366])
    table(6, "calibration_settings", "Parameter settings by calibration method",
          "Parameter~항목|Split CP|Rolling CP|ResCP", [
              ["Target coverage~목표 포함률", "90%", "90%", "90%"],
              ["Calibration sample size~보정 표본 수", 276, 276, 276],
              ["Calibration data~보정 자료", "Absolute errors~절대오차", "Absolute errors~절대오차", "Signed residuals~부호를 유지한 잔차"],
              ["Test-time updates~평가 중 보정 자료", "Fixed~고정", "Latest 276~최근 276개로 갱신", "Latest 276~최근 276개로 갱신"],
              ["Weighting~가중치", "Uniform~동일", "Uniform~동일", "Similarity and recency~유사도와 최신성"],
              ["Runs per condition~조건별 실행 횟수", 1, 1, 5],
              ["Reservoir size~리저버 크기", "—", "—", 512],
              ["Connectivity~연결 비율", "—", "—", "20%"],
              ["Activation function~활성화 함수", "—", "—", "tanh"],
              ["Spectral radius~스펙트럴 반경", "—", "—", "0.9"],
              ["Leak rate~누수율", "—", "—", "0.8"],
              ["Input scaling~입력 배율", "—", "—", "0.25"],
              ["Temperature~온도 매개변수", "—", "—", "0.3"],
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
    for h, label in zip(HORIZONS, ["10 min~10분 뒤", "30 min~30분 뒤", "1 h~1시간 뒤", "2 h~2시간 뒤"]):
        row = [label]
        for lag in (10, h*10):
            values = acf.loc[(acf.horizon == h) & (acf.lag_minutes == lag), "absolute"]
            assert len(values) == 4 and values.notna().all()
            row.append(f"{values.min():.2f}–{values.max():.2f}")
        rows.append(row)
    table(7, "acf", "Absolute error autocorrelation by forecast horizon",
          "Forecast horizon~예측 시간|10-minute lag~10분 간격 자기상관|Latest available error~최근 확인한 오차와의 자기상관",
          rows, [123, 146, 223], [1, 2], csv=True)


    data = pd.read_csv(RESULTS/"interval_summary.csv", index_col="method")
    data = data.loc[METHODS, ["picp_pct", "mpiw", "winkler"]]
    criteria = data.copy()
    criteria.picp_pct = (criteria.picp_pct-90).abs()
    bold = {(i, j+1) for j, col in enumerate(criteria)
            for i, v in enumerate(criteria[col]) if v == criteria[col].min()}
    rows = [(m, f"{c:.2f}", f"{w:.3f}", f"{s:.3f}") for m, c, w, s in data.itertuples()]
    table(8, "performance", "Overall performance of the three calibration methods",
          "Method~방법|PICP (%)|MPIW (pp)|Winkler score~Winkler 점수",
          rows, [102, 112, 130, 148], [1, 2, 3], bold)

    time = pd.read_csv(RESULTS/"interval_by_time.csv")
    time = time.query('scope == "all"').set_index(["horizon", "method", "period"]).sort_index()
    rows = []
    for h, label in zip(HORIZONS, ["10 min~10분 뒤", "30 min~30분 뒤", "1 h~1시간 뒤", "2 h~2시간 뒤"]):
        for m in METHODS:
            a, b = time.loc[(h, m, "23:00-23:59")], time.loc[(h, m, "other")]
            assert a.target_count + b.target_count == 1104
            rows.append([label, m, pct(a.picp_pct), pct(b.picp_pct), f"{a.mpiw:.3f}", f"{b.mpiw:.3f}"])
    table(9, "night", "Coverage and mean interval width by forecast horizon and observation time",
          "Horizon~예측 시간|Method~기법|Coverage\n23:00–23:59~포함률\n밤 11시대|Coverage\nOther hours~포함률\n그 외 시간|"
          "Width (pp)\n23:00–23:59~평균 폭 (%p)\n밤 11시대|Width (pp)\nOther hours~평균 폭 (%p)\n그 외 시간",
          rows, [64, 84, 86, 86, 86, 86], [2, 3, 4, 5], csv=True)

    by_method = "|Split CP|Rolling CP|ResCP"
    change = read("direction").set_index(["change", "method"])
    rows = [[label, *coverage(change.loc[key])] for key, label in
            [("fall", "Fall~하락"), ("rise", "Rise~상승"), ("other", "Other~나머지")]]
    table(10, "changes", "Coverage by humidity change over 30 minutes",
          "Humidity change~습도 변화"+by_method, rows, [150, 110, 122, 110], [1, 2, 3], csv=True)

    scales = read("scale_check").groupby("run")[["cal_radius", "test_radius"]].mean()
    switch = read("rolling_switch").groupby("run")[["gained", "lost"]].sum()
    trial = read("trials").set_index(["run", "method"])
    rows = []
    for run, a, b in scales.itertuples():
        g = switch.loc[run]
        rows.append([run, f"{a:.2f} → {b:.2f}", *coverage(trial.loc[run]),
                     f"{g.gained} / {g.lost}"])
    table(11, "cycles", "Mean 250th absolute error, coverage and changes from Split to Rolling CP",
          "Cycle~주기|250th error (pp)\nCalibration → test~250번째 절대오차 (%p)\n보정 → 평가"+by_method+
          "|Gained / lost~새로 포함 / 놓침", rows, [46, 139, 63, 78, 62, 104], [1, 2, 3, 4, 5], csv=True)

    looks = read("matched_lookback").set_index(["method", "lookback"])
    times = ["10 min~10분", "30 min~30분", "1 h~1시간", "2 h~2시간"]
    rows = [[m]+[pct(looks.loc[(m, t), "picp_pct"]) for t in HORIZONS] for m in METHODS]
    table(12, "lookback", "Coverage by lookback window at matched observation times",
          "Method~방법|"+"|".join(times), rows, [112, 95, 95, 95, 95], [1, 2, 3, 4], csv=True)

    horizons = read("matched_horizon").set_index(["horizon", "method"])
    rows = []
    for h, t in zip(HORIZONS, times):
        d = horizons.loc[h]
        rows.append([t, *coverage(d), d.winkler.idxmin(), f"{d.winkler.min():.2f}"])
    table(13, "horizons", "Coverage and lowest Winkler score by forecast horizon",
          "Horizon~예측 시간"+by_method+"|Best method~최저 점수 기법|Min. score~최저 점수",
          rows, [74, 74, 95, 74, 100, 75], [1, 2, 3, 4, 5], csv=True)

    feedback = read("feedback").query("horizon == 1").set_index(["method", "timing"])
    rows = []
    for m in METHODS:
        a, b = feedback.loc[m, "observed"], feedback.loc[m, "wait_120min"]
        rows.append([m, f"{pct(a.picp_pct)} → {pct(b.picp_pct)}",
                     f"{a.mpiw:.2f} → {b.mpiw:.2f}", f"{a.winkler:.2f} → {b.winkler:.2f}"])
    table(14, "feedback", "Ten-minute forecasts with standard and delayed feedback",
          "Method~방법|Coverage\nStandard → delayed~포함률\n기존 → 지연|Width (pp)\nStandard → delayed~평균 폭 (%p)\n기존 → 지연|Winkler score\nStandard → delayed~Winkler 점수\n기존 → 지연",
          rows, [88, 149, 130, 125], [1, 2, 3], csv=True)

    widths = read("response").query("horizon == 12").set_index(["method", "minutes"])
    rows = [[m]+[f"{widths.loc[(m, t), 'width']:.2f}" for t in [-10, 0, 30, 60, 120]]
            for m in METHODS]
    table(15, "response", "Mean two-hour interval width (pp) relative to detection of a humidity drop",
          "Method~방법|−10 min~10분 전|At detection~확인 직후|+30 min~30분 후|+1 h~1시간 후|+2 h~2시간 후",
          rows, [97, 78, 96, 77, 72, 72], [1, 2, 3, 4, 5], csv=True)

    phases = read("phase").set_index(["phase", "method"])
    rows = []
    for key, phase in [("low", "Before~반등 전"), ("rebound", "After~반등 후")]:
        for m in METHODS:
            v = phases.loc[key, m]
            tag = f" ({int(v.targets)})"
            rows.append([phase.replace("~", tag+"~")+tag, m, pct(v.picp_pct),
                         pct(v.below_pct), pct(v.above_pct),
                         f"{v.lower_margin:.2f} / {v.upper_margin:.2f}"])
    table(16, "rebound", "Coverage, directional misses and margins before and after rebound",
          "Phase (n)~시점 (개수)|Method~방법|Coverage~포함률|Below~하한 아래|Above~상한 위|Lower / upper\nmargin (pp)~하한 / 상한\n여유 (%p)",
          rows, [82, 79, 70, 68, 65, 128], [2, 3, 4, 5], csv=True)

    example = read("example").set_index(["target_clock", "method"])
    rows = []
    for t in ["23:00", "23:30"]:
        v = example.loc[t]
        e = v.residual.iloc[0]
        side, col = ("Lower~하한", "lower_margin") if e < 0 else ("Upper~상한", "upper_margin")
        rows.append([t, f"{e:+.2f}", f"{v.previous_day_residual.iloc[0]:+.2f}",
                     side, *[f"{v.loc[m,col]:.2f}" for m in METHODS]])
    table(17, "example", "T2 residuals and distances to the relevant interval bound (pp)",
          "Time~측정 시각|Residual~잔차|Prior day~전날 잔차|Bound~방향"+by_method,
          rows, [64, 65, 75, 60, 72, 86, 70], [1, 2, 4, 5, 6], csv=True)

    ab = read("component").query('scope == "rebound"').set_index("method")
    options = [(m, m) for m in METHODS]+[
        ("no_similarity", "Remove similarity weights~유사도만 제외"),
        ("no_recency", "Remove recency weights~최근 기록에 주던 추가 비중만 제외"),
        ("uniform", "Use uniform weights~모든 기록에 같은 비중"),
        ("weighted_CDF", "Use weighted quantiles without resampling~오차를 다시 뽑지 않고 가중 분위수로 계산"),
        ("same_draws_equal_tails", "Use equal 5% tails on the same sample~같은 표본에서 양쪽 5%씩 제외"),
        ("same_width_center_SVR", "Keep width and center on the SVR forecast~폭을 유지하고 중심을 SVR 예측값으로 이동"),
        ("same_center_rolling_width", "Keep center and use the Rolling CP width~중심을 유지하고 Rolling CP의 폭 사용"),
        ("same_draws_symmetric", "Use absolute errors from the same sample~같은 표본의 절대오차로 대칭 구간 구성")]
    rows = [[label, pct(ab.loc[key].picp_pct), f"{ab.loc[key].mpiw:.2f}",
             f"{ab.loc[key].winkler:.2f}"] for key, label in options]
    table(18, "variants", "Post-rebound performance of the original methods and ResCP variants",
          "Method or variant~반등 후 23개 시점|Coverage~포함률|Width (pp)~폭 (%p)|Winkler",
          rows, [261, 80, 80, 71], [1, 2, 3], csv=True)

    repeat = read("repeat_periods").query('horizon == 12 and scope != "all"')
    rows = []
    for start, group in repeat.groupby("start"):
        date = pd.Timestamp(start)+pd.Timedelta(days=6)
        dates = f"{date:%b} {date.day}–{date.day+1}~{date.month}월 {date.day}일과 {date.day+1}일"
        for key, text in [("night", "23:00–23:59"), ("other", "Other hours~그 외")]:
            rows.append([dates, text, *coverage(group[group.scope == key].set_index("method"))])
    table(19, "replication", "Two-hour coverage in additional T3 evaluation periods",
          "Test dates (2022)~2022년 평가일|Target time~측정 시각"+by_method, rows,
          [120, 112, 80, 98, 82], [2, 3, 4], csv=True)

    low = phases.loc["low"]
    assert low.below_pct.eq(100).all()
    rows = [
        ["Overall coverage~전체 포함률", *coverage(data)],
        ["Overall mean width (pp)~전체 평균 폭 (%p)", *[f"{v:.2f}" for v in data.mpiw]],
        ["Mean distance below lower bound before rebound (pp)~반등 전 하한 아래로 벗어난 평균 거리 (%p)",
         *[f"{low.loc[m, 'penalty']/20:.2f}" for m in METHODS]],
        ["Upper misses after rebound~반등 후 상한을 넘은 비율",
         *[pct(phases.loc[('rebound', m), 'above_pct']) for m in METHODS]]]
    table(20, "summary", "Overall performance and directional misses around rebound",
          "Metric~평가 항목"+by_method, rows, [245, 79, 94, 74], [1, 2, 3], csv=True)


def reference():
    files = [
        ("interval_summary.csv", "Overall results by method~세 방법의 전체 결과"),
        ("interval_conditions.csv", "Results for 192 conditions~192개 조건별 결과"),
        ("interval_runs.csv", "All 448 runs including seed replicates~초기화별 결과를 포함한 448회 실행 기록"),
        ("interval_horizons.csv", "Results by forecast horizon~예측 시간별 결과"),
        ("interval_grid.csv", "Method means by lookback and horizon~입력 길이와 예측 시간별 세 방법의 평균"),
        ("interval_trials.csv", "Means by crop cycle~재배 주기별 평균"),
        ("rescp_seeds.csv", "ResCP means by seed~ResCP 초기화에 따른 전체 평균"),
        ("rescp_pairs.csv", "Paired comparison counts by metric~같은 조건에서 다른 방법보다 ResCP의 각 지표가 낮거나 같거나 높은 횟수"),
        ("interval_night_trials.csv", "Two-hour forecasts in the 23:00 hour by cycle~밤 11시대의 2시간 뒤 예측 결과를 재배 주기별로 비교"),
        ("interval_by_time.csv", "The 23:00 hour versus all other hours~밤 11시대와 나머지 시간대의 결과"),
        ("data/intervals/predictions.csv", "Intervals, miss directions, effective sample sizes and maximum weights~시각별 구간, 이탈 방향, ResCP의 유효 표본 크기와 최대 가중치"),
        ("data/intervals/*.npz", "States, similarities, weights and draws by seed~초기화별 상태, 유사도, 가중치와 오차 추출 기록"),
        ("data/validation.csv", "Validation results for model selection~모델 선정에 사용한 검증 결과"),
        ("data/svr_residuals.csv", "Forecasts, observations and errors by time~시각별 예측값, 실제값, 오차"),
        ("model_selection.csv", "MAE, RMSE and win counts by model~모델별 MAE, RMSE, 1위 횟수"),
        ("svr_metrics.csv", "Calibration and test results for 64 conditions~64개 조건의 보정 및 평가 결과"),
        ("input_horizon.csv", "Errors by lookback and horizon~입력 길이와 예측 시간별 오차"),
        ("error_direction.csv", "Frequency of overprediction~습도를 실제보다 높게 예측한 비율"),
        ("error_quantiles.csv", "Residual and absolute error distributions~잔차와 절대오차의 분포"),
        ("acf_by_condition.csv", "Autocorrelation for each of 64 conditions~64개 조건별 자기상관"),
        ("hourly_errors.csv", "Hourly errors and large misses across all lookbacks~시간대별 오차와 네 입력에서 모두 크게 빗나간 시점 수"),
        ("acf_grid.csv", "Autocorrelation by lookback and horizon~입력 길이와 예측 시간별 자기상관"),
        ("acf_mean.csv", "Mean autocorrelation by horizon~예측 시간별 평균 자기상관"),
    ]
    table(21, "files", "Index of experimental results", "File~파일|Contents~내용", files, [168, 324])
    table(22, "licenses", "Licenses for code and research materials",
          "Material~대상|License~적용 라이선스", [
              ["Original Python code~직접 작성한 Python 코드", "MIT"],
              ["Original documentation, figures and analysis results~직접 작성한 연구 문서와 그림, 분석 결과", "CC BY 4.0"],
          ], [350, 142])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with mpl.rc_context({"pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "indoor-tables"}):
        setup()
        comparisons()
        reference()
