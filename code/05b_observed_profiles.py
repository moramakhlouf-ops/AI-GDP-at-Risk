"""Step 5b - Predictive distributions for observed (real-country) profiles, with bootstrap 90% intervals.
For each risk, the group is all country-years with that risk index >= +1 s.d.; within the group, 'low AI' and
'high AI' are the country-years below / above the group median of AI readiness. The profile is the group mean of
every regressor (year effects at sample means). Output: output/gar_observed_profiles.csv
"""
import os, numpy as np, pandas as pd
from scipy import stats, optimize
from joblib import Parallel, delayed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(ROOT, "code", "03_estimate.py"), encoding="utf8").read().split('if __name__ == "__main__":')[0])
QFIT = [0.05, 0.25, 0.50, 0.75, 0.95]


def fit_skewt(qs):
    def loss(p):
        a, b, loc, ls = np.exp(p[0]), np.exp(p[1]), p[2], np.exp(p[3])
        return np.sum((stats.jf_skew_t.ppf(QFIT, a, b, loc=loc, scale=ls) - qs) ** 2)
    best = None
    for a0 in (1.0, 3.0):
        for b0 in (1.0, 3.0):
            r = optimize.minimize(loss, [np.log(a0), np.log(b0), qs[2], np.log(max((qs[3] - qs[1]) / 1.3, 0.3))],
                                  method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
            if best is None or r.fun < best.fun:
                best = r
    p = best.x
    return stats.jf_skew_t(np.exp(p[0]), np.exp(p[1]), loc=p[2], scale=np.exp(p[3]))


Y = "growth_lead_w"
yd = pd.get_dummies(df.year, prefix="yr", drop_first=True, dtype=float)
D = pd.concat([df, yd], axis=1)
XI = BASE + INTER + CTRL + list(yd.columns)
S = sample(D, Y, XI + ["region"]).reset_index(drop=True)
xbar = S[XI].mean()
profiles, meta = [], []
for var, nice in [("POL", "political"), ("FIN", "financial"), ("GEO", "geopolitical")]:
    g = S[S[var] >= 1.0]
    med = g.AI.median()
    for lab, sub in [("Low AI (below group median)", g[g.AI < med]), ("High AI (above group median)", g[g.AI >= med])]:
        x = xbar.copy()
        for c in BASE + CTRL:
            x[c] = sub[c].mean()
        x["AIxPOL"], x["AIxFIN"], x["AIxGEO"] = x.AI * x.POL, x.AI * x.FIN, x.AI * x.GEO
        profiles.append(x[XI].values)
        meta.append({"risk": nice, "AI": lab, "n_obs": len(sub), "n_econ": sub.iso3.nunique(),
                     "AI_sd": x.AI, "risk_sd": x[var], "AIRI": sub.AIRI.mean(),
                     "examples": ", ".join(sub.name.value_counts().index[:5])})
P = np.array(profiles)


def prof_q(bd):
    e = mmqr(bd, Y, XI, QFIT, unit="region")
    a_, d_ = e["fe_mean"]
    return np.array([a_ + d_ * e["q"] + e["beta"] @ p for p in P])


def stats_of(qs):
    try:
        d = fit_skewt(qs); return [d.ppf(0.05), d.ppf(0.5), d.cdf(0)]
    except Exception:
        return [np.nan] * 3


pt = prof_q(S)
point = [stats_of(q) for q in pt]
draws = np.array(cluster_boot(prof_q, S))
st = np.array(Parallel(n_jobs=NJ)(delayed(stats_of)(draws[b, r]) for b in range(len(draws)) for r in range(len(P))))
st = st.reshape(len(draws), len(P), 3)
out = pd.DataFrame(meta)
for k, c in enumerate(["GaR5", "median", "P(g<0)"]):
    out[c] = [p[k] for p in point]
    out[c + "_lo"] = np.nanpercentile(st[:, :, k], 5, axis=0)
    out[c + "_hi"] = np.nanpercentile(st[:, :, k], 95, axis=0)
out["B"] = len(draws)
out.to_csv(os.path.join(ROOT, "output", "gar_observed_profiles.csv"), index=False)
print(out.round(2).to_string())
