"""Paired retrospective checks. No test outcomes are used to set bounds."""
from run_intervals import (DATA, WINDOW as N, SEEDS, timeline, reservoir, states_at_issue,
                           radius, np, pd)
from diagnose_intervals import KEY, save, read, METHODS

BETA = np.linspace(.001,.099,100)
POS = np.arange(N)
AGE = np.broadcast_to(POS/POS.sum(),(N,N))
EQUAL = np.full((N,N),1/N)


def sample(w, seed):
    cdf = w.cumsum(axis=1)
    cdf[:,-1] = 1.
    rng = np.random.default_rng([seed,2026])
    return np.stack([np.searchsorted(v,rng.random(N),side="right") for v in cdf])


def shortest(x, w=None):
    levels = np.stack([BETA,BETA+1-.1])
    if w is None:
        lo,hi = np.quantile(x, levels, axis=1, method="linear")
    else:
        # Left inverse of the weighted empirical CDF, no bootstrap.
        order = np.argsort(x, axis=1)
        v = np.take_along_axis(x,order,axis=1)
        cdf = np.take_along_axis(w,order,axis=1).cumsum(axis=1)
        lo,hi = np.stack([z[np.searchsorted(f,levels)] for z,f in zip(v,cdf)],axis=-1)
    k = (np.argmin(hi-lo,axis=0),POS)
    return lo[k],hi[k]


def symmetric(x):
    q = radius(x)
    return -q,q


def slim(e, lo, hi):
    assert (hi>=lo).all()
    miss = np.maximum(0,np.maximum(lo-e,e-hi))
    return np.column_stack([100*(miss==0),hi-lo,hi-lo+20*miss,
                            100*(e<lo),100*(e>hi),-lo,hi])


def pool(out, key, seed, series, masks):
    for scope, keep in masks.items():
        if not keep.any():
            continue
        for name, values in series.items():
            out.append([*key,seed,scope,name,int(keep.sum()),*values[keep].mean(axis=0)])


def reweight(states, past):
    norm = np.linalg.norm(states,axis=1,keepdims=True)
    unit = states/np.where(norm>0,norm,1)
    cos = np.take_along_axis(unit[N:] @ unit.T,past,axis=1)
    w = np.exp(cos/.3)*POS
    return w/w.sum(axis=1,keepdims=True)


def compare():
    obs = pd.read_csv("data/svr_residuals.csv",parse_dates=["origin","target_time"])
    original = read()
    ref = original.groupby(KEY+["method","seed"])
    ab, internals, rank, lag, prior = [],[],[],[],[]
    cols = ["picp_pct","mpiw","winkler","below_pct","above_pct","lower_margin","upper_margin"]
    nets = {s:reservoir(s) for s in SEEDS}
    for key,group in obs.groupby(KEY):
        run, length, h = key
        g = group.sort_values("origin").reset_index(drop=True)
        counts,past = timeline(g)
        err = g.residual.to_numpy()
        e = err[N:]
        pool_roll = err[past]
        pool_fixed = np.broadcast_to(err[:N],past.shape)
        split = symmetric(pool_fixed)
        rolling = symmetric(pool_roll)
        phase = ref.get_group((*key,"Split CP",-1)).sort_values("origin").phase.to_numpy()
        masks = {"all":np.ones(N,bool),"other":phase=="other","night":phase!="other"}
        if h==12:
            masks.update(low=phase=="low",rebound=phase=="rebound")
        time = g.target_time.to_numpy()
        mins = (time[N:,None]-time[past])/np.timedelta64(1,"m")
        previous = np.abs(mins-1440)<=30
        same = mins==1440
        release = g.origin.to_numpy()[N:]
        # Information actually available for the two symmetric rules.
        removed = {}
        for method,x,idx,bounds in [("Split CP",pool_fixed,np.broadcast_to(POS,past.shape),split),
                                    ("Rolling CP",pool_roll,past,rolling)]:
            tail = (np.abs(x)>=np.abs(e[:,None])).sum(axis=1)
            gap = (time[N:,None]-time[idx])/np.timedelta64(1,"m")
            match = gap==1440
            same_r = np.where(match,x,0).sum(axis=1)
            if h==12:
                # Recompute the conformal rank after removing yesterday's +/-30 min.
                trimmed = np.array([radius(row[np.abs(delta-1440)>30])
                                    for row,delta in zip(x,gap)])
                removed[method] = (-trimmed,trimmed)
            np.testing.assert_array_equal(tail>=27, np.abs(e)<=bounds[1])
            np.testing.assert_allclose(bounds[1]*2,
                ref.get_group((*key,method,-1)).sort_values("origin").mpiw,atol=1e-10)
            for scope,keep in masks.items():
                if not keep.any():
                    continue
                available = match.any(axis=1)&keep
                rank.append([*key,method,scope,keep.sum(),np.mean(tail[keep]),
                             np.mean(tail[keep]==0),np.mean(tail[keep]<27),
                             available.sum(),np.sum((np.abs(same_r)>=np.abs(e))&available),
                             np.mean(bounds[1][keep]),np.mean(np.abs(e[keep]))])
        # Extra waiting only, never making unavailable labels visible. Match all
        # cases after the first 12 test origins. Historical query states also lag.
        late_counts = np.searchsorted(time,g.origin.to_numpy()-np.timedelta64((12-h)*10,"m"),side="right")
        late_past = late_counts[N:,None]-N+POS
        paired = np.arange(N)>=12
        assert late_past[paired].min()>=0
        late_past[~paired]=past[~paired]
        assert (time[late_past[paired]]<=release[paired,None]).all()
        for seed in SEEDS:
            with np.load(DATA/f"{run}_L{length}_H{h}_S{seed}.npz") as trace:
                w,cos,draws = trace["weights"],trace["cosine"],trace["draws"]
                assert np.array_equal(trace["past"],past)
            full = np.take_along_axis(pool_roll,draws,axis=1)
            lo, hi = shortest(full)
            actual = ref.get_group((*key,"ResCP",seed)).sort_values("origin")
            np.testing.assert_allclose(np.column_stack([lo,hi]),
                np.column_stack([actual.lower-actual.prediction, actual.upper-actual.prediction]), atol=1e-9)
            no_age = np.exp(cos/.3)
            no_age /= no_age.sum(axis=1,keepdims=True)
            variants = {"Split CP":split, "Rolling CP":rolling, "ResCP":(lo,hi),
                        "same_draws_equal_tails":np.quantile(full,[.05,.95],axis=1),
                        "same_draws_symmetric":symmetric(full),
                        "same_width_center_SVR":((lo-hi)/2,(hi-lo)/2),
                        "same_center_rolling_width":((lo+hi)/2+rolling[0],(lo+hi)/2+rolling[1]),
                        "weighted_CDF":shortest(pool_roll,w),
                        "uniform_CDF":shortest(pool_roll,EQUAL)}
            for name,weight in [("no_similarity",AGE),("no_recency",no_age),("uniform",EQUAL)]:
                variants[name] = shortest(np.take_along_axis(pool_roll,sample(weight,seed),axis=1))
            results = {name:slim(e,*bounds) for name,bounds in variants.items()}
            pool(ab,key,seed,results,masks)
            if h==12:
                drop_band = w*(~previous)
                drop_band /= drop_band.sum(axis=1,keepdims=True)
                removed["ResCP"] = shortest(np.take_along_axis(pool_roll,sample(drop_band,seed),axis=1))
                for name in METHODS:
                    for setting,mat in [("original",results[name]),("remove_day_band",slim(e,*removed[name]))]:
                        for scope,sel in masks.items():
                            if sel.any():
                                prior.append([*key,seed,scope,name,setting,sel.sum(),*mat[sel].mean(axis=0)])
            # Sum weights on the same observation clock one day earlier.
            # Compute excess weight relative to the linear recency distribution.
            same_w=(w*same).sum(axis=1)
            band_w=(w*previous).sum(axis=1)
            stats=np.column_stack([1/(w*w).sum(axis=1),w.max(axis=1),
                                  same_w, (AGE*same).sum(axis=1),same.any(axis=1),
                                  band_w,(AGE*previous).sum(axis=1),previous.mean(axis=1),
                                  previous[POS,w.argmax(axis=1)],
                                  (w*(pool_roll>0)).sum(axis=1),
                                  (w*(pool_roll>=e[:,None])).sum(axis=1),
                                  (w*(pool_roll<=e[:,None])).sum(axis=1),actual.beta,
                                  (w*(np.abs(pool_roll)>=np.abs(e[:,None]))).sum(axis=1)])
            pool(internals,key,seed,{"ResCP":stats},masks)
            if h!=12:
                late_states = states_at_issue(err,late_counts,nets[seed])
                late_w = reweight(late_states,late_past)
                delayed_pool = err[late_past]
                delayed = shortest(np.take_along_axis(delayed_pool,sample(late_w,seed),axis=1))
            else:
                delayed_pool,delayed = pool_roll,(lo,hi)
            delay = {"Split CP":split, "Rolling CP":symmetric(delayed_pool),"ResCP":delayed}
            for name in METHODS:
                for timing,mat in [("observed",results[name]),("wait_120min",slim(e,*delay[name]))]:
                    lag.append([*key, seed,name,timing,paired.sum(),*mat[paired].mean(axis=0)])
        if key[1:]==(12,12):
            print("Completed",run,flush=True)
    fields = KEY+["seed","scope","method","n"]
    diagnostics = ["ess","peak_weight","day_weight","day_recency","day_available",
                   "band_weight","band_recency","band_equal","top_in_band","positive_mass",
                   "mass_ge_observed","mass_le_observed","beta","mass_ge_absolute"]
    for data,name,labels in [(ab,"component",cols),(internals,"weights",diagnostics)]:
        frame = pd.DataFrame(data,columns=fields+labels)
        groups = ["scope","method"]
        # Weight by forecast rows, not by trials with different phase counts.
        for by,suffix in [(groups+["horizon"],""),(groups+["horizon","run"],"_trial"),
                          (groups+["horizon","seed"],"_seed")]:
            numer = frame[labels].mul(frame.n,axis=0).groupby([frame[k] for k in by]).sum()
            den = frame.groupby(by).n.sum()
            agg = numer.div(den,axis=0)
            save(name+suffix,agg.reset_index())
        if name=="component":
            # Overall ablation comparisons weight the 64 original conditions equally.
            save("components_overall",frame[frame.scope=="all"].groupby("method")[cols].mean().reset_index())
    save("history_rank",pd.DataFrame(rank,columns=KEY+["method","scope","n","tail_count",
          "outside_history_fraction","miss_fraction","previous_day_n","previous_day_as_large_n",
          "radius","mae"]))
    lag_df=pd.DataFrame(lag,columns=KEY+["seed","method","timing","n"]+cols)
    save("feedback",lag_df.groupby(["horizon","method","timing"])[cols].mean().reset_index())
    df=pd.DataFrame(prior,columns=KEY+["seed","scope","method","setting","n"]+cols)
    by=["scope","method","setting"]
    totals=df[cols].mul(df.n,axis=0).groupby([df[k] for k in by]).sum()
    save("remove_day",totals.div(df.groupby(by).n.sum(),axis=0).reset_index())


if __name__=="__main__":
    compare()
