"""Offline replay of 90% forecast intervals. Inputs are produced by predict_svr.py."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
from math import ceil
import numpy as np
import pandas as pd

WINDOW = 276
ALPHA = .1
DIM = 512
SEEDS = range(5)
KEY = ["run", "lookback", "horizon"]
METRICS = ["picp_pct", "mpiw", "winkler", "below_pct", "above_pct"]
DATA = Path("data/intervals")
OUT = Path("results")


def reservoir(seed):
    """Single-layer ESN. Reuse the same initialization for all conditions of a seed."""
    rng = np.random.default_rng(seed)
    inp = rng.choice([-0.25, 0.25], DIM)
    bias = rng.choice([-1., 1.], DIM)
    w = rng.uniform(-.5, .5, (DIM, DIM))
    w.flat[rng.permutation(w.size)[:int(.8*w.size)]] = 0
    w *= .9 / np.max(np.abs(np.linalg.eigvals(w)))
    return w, inp, bias


def timeline(g):
    # Keys are issuance times, not the position of the row in a stacked dataset.
    origins = g.origin.to_numpy()
    targets = g.target_time.to_numpy()
    assert g.origin.is_unique and g.origin.is_monotonic_increasing
    assert g.target_time.is_unique and g.target_time.is_monotonic_increasing
    assert (g.target_time-g.origin == pd.Timedelta(minutes=10*int(g.horizon.iloc[0]))).all()
    n = WINDOW
    assert list(g.split) == ["cal"]*n + ["test"]*n
    assert targets[n-1] < origins[n]
    np.testing.assert_allclose(g.observed-g.prediction, g.residual, atol=1e-10, rtol=0)
    # Observations at the origin are available before issuing the next forecast.
    counts = np.searchsorted(targets, origins, side="right")
    past = counts[n:, None] - n + np.arange(n)
    assert past.min() >= 0 and (targets[past] <= origins[n:, None]).all()
    return counts, past


def radius(errors):
    n = errors.shape[-1]
    rank = ceil((n+1)*(1-ALPHA))
    return np.partition(np.abs(errors), rank-1, axis=-1)[..., rank-1]


def baseline(g, past):
    errors = g.residual.to_numpy()
    point = g.prediction.to_numpy()[WINDOW:]
    for method, hist in (("Split CP", errors[:WINDOW]), ("Rolling CP", errors[past])):
        q = radius(hist)
        yield score(g, method, -1, point-q, point+q)


def states_at_issue(errors, counts, network):
    # Fit scaling on calibration only, then replay its history. Never refit on test.
    mu, sd = errors[:WINDOW].mean(), errors[:WINDOW].std()
    w, inp, bias = network
    state = np.zeros(DIM)
    states = np.empty((len(counts), DIM))
    cursor = 0
    for i, available in enumerate(counts):
        # No state transition if nothing has been observed, including across gaps.
        while cursor < available:
            z = (errors[cursor]-mu)/(sd if sd > 0 else 1.)
            state = .2*state + .8*np.tanh(w @ state + inp*z + bias)
            cursor += 1
        states[i] = state
    return states


def rescp(g, counts, past, network, seed):
    """Match each past issue state to its own subsequently observed signed residual."""
    err = g.residual.to_numpy()
    states = states_at_issue(err, counts, network)
    norms = np.linalg.norm(states, axis=1, keepdims=True)
    # Cold-start states have no prior residual. Give them a neutral similarity.
    unit = states / np.where(norms > 0, norms, 1.)
    query = unit[WINDOW:]
    cosine = np.take_along_axis(query @ unit.T, past, axis=1)
    logits = cosine / .3
    weights = np.exp(logits-logits.max(axis=1, keepdims=True))*np.arange(WINDOW)
    weights /= weights.sum(axis=1, keepdims=True)
    cdf = weights.cumsum(axis=1)
    cdf[:, -1] = 1.
    rng = np.random.default_rng([seed, 2026])
    # Common random numbers reduce Monte Carlo differences between conditions.
    draws = np.stack([np.searchsorted(row, rng.random(WINDOW), side="right") for row in cdf])
    sampled = np.take_along_axis(err[past], draws, axis=1)
    beta = np.linspace(.001, ALPHA-.001, 100)
    low, high = np.quantile(sampled, [beta, beta+1-ALPHA], axis=1, method="linear")
    best = np.argmin(high-low, axis=0)
    ix = (best, np.arange(len(best)))
    point = g.prediction.to_numpy()[WINDOW:]
    frame = score(g, "ResCP", seed, point+low[ix], point+high[ix])
    frame["ess"] = 1./np.square(weights).sum(axis=1)
    frame["beta"] = beta[best]
    frame["max_weight"] = weights.max(axis=1)
    frame["top_origin"] = g.origin.to_numpy()[past[np.arange(len(best)), weights.argmax(axis=1)]]
    trace = dict(states=states, cosine=cosine, weights=weights, past=past.astype("int16"),
                 draws=draws.astype("int16"), available=counts.astype("int16"),
                 origin=g.origin.to_numpy(), target_time=g.target_time.to_numpy(),
                 residual=err)
    return frame, trace


def score(g, method, seed, lower, upper):
    out = g.iloc[WINDOW:].reset_index(drop=True).copy()
    out["method"], out["seed"] = method, seed
    out["lower"], out["upper"] = lower, upper
    assert np.isfinite([lower, upper]).all() and (lower <= upper).all()
    y = out.observed.to_numpy()
    out["below_pct"], out["above_pct"] = 100*(y < lower), 100*(y > upper)
    out["picp_pct"] = 100 - out.below_pct - out.above_pct
    out["mpiw"] = upper-lower
    out["winkler"] = upper-lower + (2/ALPHA)*np.maximum(0, np.maximum(lower-y, y-upper))
    return out


def summarize(all_rows):
    by_seed = all_rows.groupby(KEY+["method","seed"])[METRICS].mean()
    per = by_seed.groupby(KEY+["method"]).mean()
    assert len(per)==192 and len(by_seed)==448
    assert np.allclose(per.picp_pct+per.below_pct+per.above_pct, 100)
    per.to_csv(OUT/"interval_conditions.csv", float_format="%.6f")
    by_seed.to_csv(OUT/"interval_runs.csv", float_format="%.6f")
    summary = per.groupby("method").mean()
    summary.to_csv(OUT/"interval_summary.csv", float_format="%.6f")
    per.groupby(["horizon","method"]).mean().to_csv(OUT/"interval_horizons.csv", float_format="%.6f")
    # Compare like observation times across the four lead times. Each horizon
    # retains all 276 test origins for the primary analysis above.
    shared = all_rows.groupby(["run", "target_time"]).horizon.transform("nunique").eq(4)
    period = np.where(all_rows.target_time.dt.hour.eq(23), "23:00-23:59", "other")
    subsets = []
    for label, use in [("all", np.ones(len(all_rows), dtype=bool)), ("shared", shared)]:
        selected = all_rows.assign(period=period).loc[use]
        for (h, method, block), g in selected.groupby(["horizon", "method", "period"]):
            n = len(g[["run", "target_time"]].drop_duplicates())
            assert len(g) == n*4*(len(SEEDS) if method == "ResCP" else 1)
            subsets.append(dict(scope=label, horizon=h, method=method, period=block,
                                target_count=n, **g[METRICS].mean().to_dict()))
    pd.DataFrame(subsets).to_csv(OUT/"interval_by_time.csv", index=False, float_format="%.6f")
    print(summary.round(4).to_string())


def main():
    DATA.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv("data/svr_residuals.csv", parse_dates=["origin","target_time"])
    assert len(df)==64*2*WINDOW and df.groupby(KEY).ngroups==64
    inputs, frames = [], []
    for key, g in df.groupby(KEY):
        g = g.sort_values("origin").reset_index(drop=True)
        counts, past = timeline(g)
        inputs.append((key, g, counts, past))
        frames.extend(baseline(g, past))
    for seed in SEEDS:
        network = reservoir(seed)
        for (run, lookback, horizon), g, counts, past in inputs:
            frame, trace = rescp(g, counts, past, network, seed)
            frames.append(frame)
            np.savez(DATA/f"{run}_L{lookback}_H{horizon}_S{seed}.npz", **trace)
        print(f"Finished seed {seed}", flush=True)
    rows = pd.concat(frames, ignore_index=True)
    assert len(rows)==448*WINDOW
    assert not rows.duplicated(KEY+["method","seed","origin"]).any()
    rows.to_csv(DATA/"predictions.csv", index=False)
    summarize(rows)


if __name__ == "__main__":
    main()
