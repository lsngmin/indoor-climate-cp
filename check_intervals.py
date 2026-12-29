"""Audit completed forecasts and replay all four lead times with changed future labels."""
from run_intervals import DATA, OUT, WINDOW, KEY, SEEDS, METRICS, timeline, reservoir, rescp, baseline
import numpy as np
import pandas as pd

close = np.testing.assert_allclose


def check_future(g, net):
    # Test at the first forecast and inside the rolling window.
    counts, past = timeline(g)
    assert counts[WINDOW] == WINDOW
    assert g.origin.iloc[WINDOW]-g.origin.iloc[WINDOW-1] == pd.Timedelta(minutes=130)

    def predict(x):
        frame, _ = rescp(x, counts, past, net, 0)
        return np.stack([a[["lower", "upper"]].to_numpy()
                         for a in [*baseline(x, past), frame]])

    expected = predict(g)
    for k in (0, 120):
        changed = g.copy()
        unseen = g.target_time > g.origin.iloc[WINDOW+k]
        changed.loc[unseen, ["observed", "residual"]] += 50
        fresh = predict(changed)
        close(fresh[:, :k+1], expected[:, :k+1], atol=0, rtol=0)
        assert not np.array_equal(fresh[2, k+1:], expected[2, k+1:])


def audit_trace(g, r, key, seed):
    run, length, horizon = key
    with np.load(DATA/f"{run}_L{length}_H{horizon}_S{seed}.npz") as t:
        idx, weights, cosine = t["past"], t["weights"], t["cosine"]
        states, draws = t["states"], t["draws"]
        assert states.shape == (552, 512) and np.isfinite(states).all()
        assert idx.shape == weights.shape == cosine.shape == draws.shape == (276, 276)
        assert (draws >= 0).all() and (draws < WINDOW).all()
        assert np.array_equal(t["origin"], g.origin.to_numpy())
        assert np.array_equal(t["target_time"], g.target_time.to_numpy())
        close(t["residual"], g.residual)
        assert (t["target_time"][idx] <= t["origin"][WINDOW:, None]).all()
        assert np.all(np.diff(idx, axis=1) == 1)
        assert (t["target_time"][idx[:, -1]+1] > t["origin"][WINDOW:]).all()
        close(weights.sum(axis=1), 1)
        assert (weights >= 0).all() and np.abs(cosine).max() <= 1.000001
        close(1/(weights**2).sum(axis=1), r.ess)
        # Independently reconstruct sampled intervals at the start, middle and end.
        for k in (0, 137, 275):
            s = states[idx[k]]
            q = states[WINDOW+k]
            denom = np.linalg.norm(s, axis=1)*np.linalg.norm(q)
            cos = (s @ q)/np.where(denom > 0, denom, 1.)
            close(cos, cosine[k], atol=1e-10)
            w = np.exp(cos/.3)*np.arange(WINDOW)
            close(w/w.sum(), weights[k])
            vals = t["residual"][idx[k, draws[k]]]
            bounds = np.quantile(vals, [r.beta.iloc[k], .9+r.beta.iloc[k]])
            close(bounds + r.prediction.iloc[k], [r.lower.iloc[k], r.upper.iloc[k]], atol=1e-9)


def main():
    df = pd.read_csv("data/svr_residuals.csv", parse_dates=["origin","target_time"])
    rows = pd.read_csv(DATA/"predictions.csv", parse_dates=["origin","target_time"], low_memory=False)
    assert len(rows)==123648 and rows.groupby(KEY+["method"]).ngroups==192
    assert rows.groupby(KEY+["method","seed"]).size().eq(WINDOW).all()
    assert rows.split.eq("test").all()
    assert not rows.duplicated(KEY+["method","seed","origin"]).any()
    inside = rows.observed.between(rows.lower, rows.upper)
    close(rows.picp_pct, 100*inside)
    close(rows.mpiw, rows.upper-rows.lower)
    close(rows.winkler, rows.mpiw+20*((rows.lower-rows.observed).clip(lower=0)
                                    +(rows.observed-rows.upper).clip(lower=0)), atol=1e-10)
    net = reservoir(0)
    grouped = rows.groupby(KEY)
    for key, g in df.groupby(KEY):
        g = g.sort_values("origin").reset_index(drop=True)
        if key[:2]==("T1", 1):
            check_future(g, net)
        valid = g.iloc[WINDOW:]
        part = grouped.get_group(key)
        assert len(part)==7*WINDOW
        for (method, seed), r in part.groupby(["method", "seed"]):
            r = r.sort_values("origin")
            for col in ("origin","target_time","prediction","observed"):
                assert np.array_equal(r[col].to_numpy(), valid[col].to_numpy())
            if method=="ResCP":
                assert seed in SEEDS
                audit_trace(g, r, key, seed)
            else:
                assert method in ("Split CP","Rolling CP") and seed == -1
                first = g.residual.iloc[:WINDOW].abs().sort_values().iloc[249]
                for k in (0, 1, 12, 120, 275):
                    recent = g.loc[g.target_time<=r.origin.iloc[k],"residual"].tail(WINDOW)
                    rad = first if method=="Split CP" else sorted(recent.abs())[249]
                    close([r.lower.iloc[k],r.upper.iloc[k]],r.prediction.iloc[k]+np.array([-rad,rad]))
    summary = pd.read_csv(OUT/"interval_conditions.csv")
    recomputed = rows.groupby(KEY+["method"])[METRICS].mean().sort_index()
    close(recomputed, summary.set_index(KEY+["method"])[METRICS].sort_index(), atol=5.1e-7, rtol=0)
    print("PASS: 192 conditions, 448 runs, 123648 predictions, 320 traces and future-label replay")


if __name__ == "__main__":
    main()
