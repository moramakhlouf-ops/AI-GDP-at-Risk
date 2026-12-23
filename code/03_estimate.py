"""Step 3 - Growth-at-Risk estimation.

Main estimator: Method-of-Moments Quantile Regression with region and year fixed effects
(Machado & Santos Silva, 2019, J. Econometrics), location-scale model
    g_{i,t+h} = a_i + X_it'b + (d_i + X_it'c) U_it
    => Q_g(tau | X, i) = [a_i + d_i q(tau)] + X'[b + c q(tau)]
Inference: country-cluster (block) bootstrap, B = 999 replications for every model (MMQR and pooled QR).
p-values: two-sided normal approximation using the bootstrap standard error (so that stars follow the reported
standard errors); percentile-bootstrap p-values are kept as a check (key "p_pct").
Comparison estimators: pooled QR (Koenker-Bassett, same cluster bootstrap), OLS, and within-country MMQR.
Revision additions: location-scale test, extended robustness, IMF advanced/EMDE split, pre-sample readiness x
common-shock design with country FE (main panel and 2000-2024 long panel), out-of-sample tail forecast test.
Output: output/results.pkl
"""
import os, pickle, warnings, numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg
from scipy import stats
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")
B = int(os.environ.get("BOOT", 999))
NJ = int(os.environ.get("NJOBS", 10))
SEED = 20240517
TAUS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
GRID = np.round(np.arange(0.05, 0.951, 0.025), 3)
T3 = [0.05, 0.50, 0.95]
HUBS = ["SGP", "HKG", "MAC", "LUX", "IRL", "MLT"]
IMF_ADV = ["AND", "AUS", "AUT", "BEL", "CAN", "HRV", "CYP", "CZE", "DNK", "EST", "FIN", "FRA", "DEU", "GRC", "HKG", "ISL",
           "IRL", "ISR", "ITA", "JPN", "KOR", "LVA", "LTU", "LUX", "MAC", "MLT", "NLD", "NZL", "NOR", "PRT", "PRI", "SMR",
           "SGP", "SVK", "SVN", "ESP", "SWE", "CHE", "TWN", "GBR", "USA"]   # IMF WEO advanced economies (April 2025)


def zs(s):
    return (s - s.mean()) / s.std()


def prep(df):
    df = df.copy()
    # outcome winsorised at the pooled 1st/99th percentiles (tourism / oil / conflict outliers such as Macao, Guyana, Libya)
    for _v in ["growth_lead", "gdp_growth", "growth_lead_gni"]:
        if _v in df:
            _lo, _hi = df[_v].quantile([0.01, 0.99]); df[_v + "_w"] = df[_v].clip(_lo, _hi)
    df["AI"] = zs(df["AIRI"])
    df["AIp"] = zs(df["airi_pca"])
    for r in ["POL", "FIN", "GEO"]:
        df[f"AIx{r}"] = df["AI"] * df[r]
    return df


raw = pd.read_csv(os.path.join(ROOT, "data", "panel.csv"))
raw["growth_lead_gni"] = np.where(raw.iso3 == "IRL", raw["gni_growth_lead"], raw["growth_lead"])
df = prep(raw)
CTRL = ["growth_lag", "ln_gdppc", "investment", "trade_open", "pop_growth"]
XTRA = ["resource_rents", "tourism_receipts", "eci", "gov_debt", "private_credit", "stringency_lead"]
BASE = ["AI", "POL", "FIN", "GEO"]
INTER = ["AIxPOL", "AIxFIN", "AIxGEO"]
LABEL = {"AI": "AI readiness", "POL": "Political risk", "FIN": "Financial risk", "GEO": "Geopolitical risk",
         "AIxPOL": "AI x Political risk", "AIxFIN": "AI x Financial risk", "AIxGEO": "AI x Geopolitical risk",
         "growth_lag": "Lagged growth", "ln_gdppc": "ln GDP per capita", "investment": "Investment/GDP",
         "trade_open": "Trade openness", "pop_growth": "Population growth"}


def sample(d, y, X):
    return d.dropna(subset=[y] + X + ["iso3"]).copy()


# ------------------------------------------------------------------ MMQR
def within(M, g):
    M = pd.DataFrame(M)
    return (M - M.groupby(g).transform("mean")).values


def mmqr(d, y, X, taus, unit="iso3"):
    g = d[unit].values
    Y, Xm = d[y].values, d[X].values
    Xw, Yw = within(Xm, g), within(Y, g).ravel()
    b = np.linalg.lstsq(Xw, Yw, rcond=None)[0]
    a = pd.Series(Y - Xm @ b).groupby(g).transform("mean").values
    R = Y - a - Xm @ b
    A = np.abs(R)
    c = np.linalg.lstsq(Xw, within(A, g).ravel(), rcond=None)[0]
    dlt = pd.Series(A - Xm @ c).groupby(g).transform("mean").values
    S0 = dlt + Xm @ c
    floor = 0.1 * np.median(A)
    S = np.maximum(S0, floor)   # scale floor guards against near-zero fitted scale
    U = R / S
    q = np.quantile(U, taus)
    beta = b[None, :] + q[:, None] * c[None, :]
    return {"beta": beta, "loc": b, "scale": c, "q": q, "a": a, "d": dlt, "fe_mean": (a.mean(), dlt.mean()),
            "U": U, "S": S, "R": R, "S_min": float(S0.min()), "S_med": float(np.median(S0)),
            "n_nonpos": int((S0 <= 0).sum()), "n_floor": int((S0 < floor).sum())}


def pooled_qr(d, y, X, taus, fe="region"):
    Z = sm.add_constant(pd.concat([d[X], pd.get_dummies(d[fe], drop_first=True, dtype=float)], axis=1), has_constant="add")
    out = []
    for t in taus:
        f = QuantReg(d[y].values, Z.values).fit(q=t, max_iter=5000)
        out.append(np.asarray(f.params)[1:1 + len(X)])
    return np.array(out)


# ------------------------------------------------------------------ cluster bootstrap (parallel, reproducible)
def _resample(d, groups, ids, pick):
    idx = np.concatenate([groups[k] for k in pick])
    bd = d.iloc[idx].copy()
    bd["iso3"] = np.repeat([f"{k}_{j}" for j, k in enumerate(pick)], [len(groups[k]) for k in pick])
    return bd


def _chunk(fun, d, groups, ids, picks):
    out = []
    for pick in picks:
        try:
            out.append(fun(_resample(d, groups, ids, pick)))
        except Exception:
            out.append(None)
    return out


def cluster_boot(fun, d, B=B, seed=SEED):
    d = d.reset_index(drop=True)
    ids = d.iso3.unique()
    groups = {k: np.where(d.iso3.values == k)[0] for k in ids}
    rng = np.random.default_rng(seed)
    picks = [rng.choice(ids, size=len(ids), replace=True) for _ in range(B)]
    chunks = np.array_split(np.arange(B), NJ * 2)
    res = Parallel(n_jobs=NJ)(delayed(_chunk)(fun, d, groups, ids, [picks[i] for i in ch]) for ch in chunks)
    draws = [r for part in res for r in part if r is not None]
    return draws


def summarise(beta, draws):
    draws = np.array(draws)
    se = draws.std(axis=0)
    z = beta / np.where(se > 0, se, np.nan)
    return {"draws": draws, "se": se, "lo": np.percentile(draws, 5, axis=0), "hi": np.percentile(draws, 95, axis=0),
            "lo95": np.percentile(draws, 2.5, axis=0), "hi95": np.percentile(draws, 97.5, axis=0),
            "p": 2 * (1 - stats.norm.cdf(np.abs(z))),
            "p_pct": np.clip(2 * np.minimum((draws <= 0).mean(0), (draws >= 0).mean(0)), 1 / (len(draws) + 1), 1),
            "B": len(draws)}


def run_mmqr(d, y, X, taus=TAUS, boot=True, B_=B, fe="region"):
    d = sample(d, y, X + [fe])
    est = mmqr(d, y, X, taus, unit=fe)
    out = {"X": X, "taus": list(taus), "beta": est["beta"], "loc": est["loc"], "scale": est["scale"], "q": est["q"],
           "fe_mean": est["fe_mean"], "n": len(d), "N": d.iso3.nunique(), "est": est}
    if boot:
        unit = fe
        draws = cluster_boot(lambda bd: mmqr(bd, y, X, taus, unit=unit)["beta"], d, B=B_)
        out.update(summarise(est["beta"], draws))
    return out


def run_pooled_qr(d, y, X, taus=TAUS, boot=True):
    """pooled Koenker-Bassett QR with region + year FE; inference from the same country-cluster bootstrap"""
    d = sample(d, y, X + ["region"])
    beta = pooled_qr(d, y, X, taus)
    res = {"X": X, "taus": list(taus), "beta": beta, "n": len(d)}
    if boot:
        res.update(summarise(beta, cluster_boot(lambda bd: pooled_qr(bd, y, X, taus), d)))
    # legacy dict form {tau: (b, se, p)}
    for i, t in enumerate(taus):
        res[t] = (beta[i], res["se"][i] if boot else None, res["p"][i] if boot else None)
    return res


def run_ls_test(d, y, X, vars_, taus=T3):
    """Location-scale restriction test: MMQR vs unrestricted pooled QR on the same bootstrap draws.
    H0: the restricted (MMQR) and unrestricted (QR) slopes coincide; reported per variable/quantile and jointly."""
    d = sample(d, y, X + ["region"])
    idx = [X.index(v) for v in vars_]
    f = lambda bd: (mmqr(bd, y, X, taus, unit="region")["beta"][:, idx] - pooled_qr(bd, y, X, taus)[:, idx])
    pt = mmqr(d, y, X, taus, unit="region")["beta"][:, idx] - pooled_qr(d, y, X, taus)[:, idx]
    dr = np.array(cluster_boot(f, d))
    se = dr.std(axis=0)
    p = 2 * (1 - stats.norm.cdf(np.abs(pt / se)))
    v = pt.ravel(); V = np.cov(dr.reshape(len(dr), -1).T)
    w = float(v @ np.linalg.pinv(V) @ v)
    # slope-equality across quantiles in unrestricted QR (Q05 vs Q95) and MMQR proportionality check
    return {"vars": vars_, "taus": taus, "diff": pt, "se": se, "p": p, "wald": w, "df": len(v),
            "p_joint": float(1 - stats.chi2.cdf(w, len(v)))}


def run_feols(d, y, X):
    d = sample(d, y, X)
    g = d.iso3.values
    yd_ = pd.get_dummies(d.year, prefix="fy", drop_first=True, dtype=float)
    Xa = pd.concat([d[X], yd_], axis=1)
    Xw = within(Xa.values, g); Yw = within(d[y].values, g).ravel()
    m = sm.OLS(Yw, Xw).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g)[0]})
    k = len(X)
    return {"X": X, "b": np.asarray(m.params)[:k], "se": np.asarray(m.bse)[:k], "p": np.asarray(m.pvalues)[:k],
            "n": len(d), "N": d.iso3.nunique()}


def pinball(y, q, t):
    u = y - q
    return np.mean(np.maximum(t * u, (t - 1) * u))


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    R = {"LABEL": LABEL, "TAUS": TAUS, "GRID": list(GRID), "CTRL": CTRL, "B": B}
    Y = "growth_lead_w"     # h = 1 : growth in t+1 on conditions in t (IMF GaR convention)
    yd = pd.get_dummies(df.year, prefix="yr", drop_first=True, dtype=float)
    YD = list(yd.columns)
    D = pd.concat([df, yd], axis=1)
    XB = BASE + CTRL + YD
    XI = BASE + INTER + CTRL + YD
    R["YD"] = YD

    print("baseline ...", flush=True)
    R["base"] = run_mmqr(D, Y, XB)
    print("interactions ...", flush=True)
    R["inter"] = run_mmqr(D, Y, XI)
    print("fine grid ...", flush=True)
    R["grid"] = run_mmqr(D, Y, XI, taus=GRID)
    R["grid_base"] = run_mmqr(D, Y, XB, taus=GRID)
    R["base_raw"] = run_mmqr(D, "growth_lead", XB, boot=False)
    print("pooled QR (cluster bootstrap) ...", flush=True)
    R["pooled_base"] = run_pooled_qr(D, Y, XB)
    R["pooled_inter"] = run_pooled_qr(D, Y, XI)
    print("location-scale test ...", flush=True)
    R["ls_test"] = run_ls_test(D, Y, XI, ["AI", "AIxPOL", "AIxFIN", "AIxGEO"])
    # OLS benchmark with region + year FE
    dd = sample(D, Y, XI + ["region"])
    Z = sm.add_constant(pd.concat([dd[XI], pd.get_dummies(dd.region, drop_first=True, dtype=float)], axis=1))
    m = sm.OLS(dd[Y], Z).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(dd.iso3)[0]})
    R["ols_inter"] = (m.params[XI].values, m.bse[XI].values, m.pvalues[XI].values)
    dd = sample(D, Y, XB + ["region"])
    Z = sm.add_constant(pd.concat([dd[XB], pd.get_dummies(dd.region, drop_first=True, dtype=float)], axis=1))
    m = sm.OLS(dd[Y], Z).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(dd.iso3)[0]})
    R["ols_base"] = (m.params[XB].values, m.bse[XB].values, m.pvalues[XB].values)

    br = R["inter"]
    i05, i95 = TAUS.index(0.05), TAUS.index(0.95)
    diff = br["draws"][:, i05, :] - br["draws"][:, i95, :]
    pt = br["beta"][i05] - br["beta"][i95]
    R["tail_test"] = {"diff": pt, "se": diff.std(axis=0), "p": 2 * (1 - stats.norm.cdf(np.abs(pt / diff.std(axis=0))))}

    # descriptive facts used in the text
    S = sample(D, Y, XI + ["region"])
    p5 = S[Y].quantile(0.05)
    R["facts"] = {"corr_airi_pol": float(S[["AIRI", "POL"]].corr().iloc[0, 1]),
                  "corr_airing_pol": float(S[["AIRI_ng", "POL"]].corr().iloc[0, 1]),
                  "corr_airi_gdppc": float(S[["AIRI", "ln_gdppc"]].corr().iloc[0, 1]),
                  "n_below_p5": int((S[Y] < p5).sum()), "n_below_p5_2020": int(((S[Y] < p5) & (S.year == 2019)).sum()),
                  "skew_raw": float(S["growth_lead"].skew()), "kurt_raw": float(S["growth_lead"].kurt()),
                  "skew_w": float(S[Y].skew()), "p5": float(p5), "median": float(S[Y].median()),
                  "scale_base": {k: R["base"]["est"][k] for k in ("S_min", "S_med", "n_nonpos", "n_floor")},
                  "scale_inter": {k: R["inter"]["est"][k] for k in ("S_min", "S_med", "n_nonpos", "n_floor")}}
    v23 = pd.read_csv(os.path.join(OUT, "airi_validation_2023.csv"))
    v23s = v23[v23.iso3.isin(S.iso3.unique())]
    R["facts"]["valid"] = {"aipi_r": float(v23s[["AIRI", "aipi_2023"]].corr().iloc[0, 1]),
                           "aipi_n": int(v23s[["AIRI", "aipi_2023"]].dropna().shape[0]),
                           "gairi_r": float(v23s[["AIRI", "oxford_gairi_2023"]].corr().iloc[0, 1]),
                           "gairi_n": int(v23s[["AIRI", "oxford_gairi_2023"]].dropna().shape[0])}
    print("facts", R["facts"], flush=True)

    # ---------------- robustness (q = 0.05, 0.50, 0.95), all with B bootstrap replications
    rob = {}
    def put(name, d, y, X, fe="region"):
        rob[name] = run_mmqr(d, y, X, taus=T3, fe=fe)
        print("  rob", name, rob[name]["n"], rob[name]["N"], flush=True)

    def swap_ai(d, col):
        d = d.copy(); d["AI"] = zs(d[col])
        for r in ["POL", "FIN", "GEO"]:
            d[f"AIx{r}"] = d["AI"] * d[r]
        return d

    put("Baseline (MMQR, region+year FE, winsorised)", D, Y, XI)
    put("Contemporaneous growth (h=0)", D, "gdp_growth_w", XI)
    put("PCA-based AI index", swap_ai(D, "airi_pca"), Y, XI)
    put("AI index without governance pillar", swap_ai(D, "AIRI_ng"), Y, XI)
    put("AI index without ICT service exports", swap_ai(D, "AIRI_noict"), Y, XI)
    for pcol, pname in [("P_Digital infrastructure", "Pillar: digital infrastructure only"),
                        ("P_Human capital", "Pillar: human capital only"),
                        ("P_Innovation & digital trade", "Pillar: innovation & digital trade only"),
                        ("P_Regulation & governance", "Pillar: regulation & governance only")]:
        put(pname, swap_ai(D, pcol), Y, XI)
    put("AI-specific: AI publications per capita", swap_ai(D, "ai_pubs_pc"), Y, XI)
    put("Excl. COVID outcome years 2020-21", D[~D.year.isin([2019, 2020])], Y, [x for x in XI if x not in ("yr_2019", "yr_2020")])
    put("No macro controls", D, Y, BASE + INTER + YD)
    put("Without ln GDP per capita", D, Y, [x for x in XI if x != "ln_gdppc"])
    put("Extra controls (rents, tourism, ECI, debt, credit, stringency)", D, Y, XI + XTRA)
    put("Raw (unwinsorised) outcome", D, "growth_lead", XI)
    Dw = D.copy(); lo, hi = Dw["growth_lead"].quantile([0.025, 0.975]); Dw[Y] = Dw["growth_lead"].clip(lo, hi)
    put("Winsorised at 2.5/97.5%", Dw, Y, XI)
    put("Financial risk with change in credit/GDP", D.assign(FIN=D.FIN_dcredit, AIxFIN=D.AI * D.FIN_dcredit), Y, XI)
    put("Excl. trade hubs (SGP, HKG, MAC, LUX, IRL, MLT)", D[~D.iso3.isin(HUBS)], Y, XI)
    put("GNI instead of GDP growth for Ireland", D.assign(growth_lead_w=D.growth_lead_gni_w), Y, XI)
    Dg = D.dropna(subset=["GEO_country"]).copy()
    Dg["GEO"] = zs(Dg.GEO_country); Dg["AIxGEO"] = Dg.AI * Dg.GEO
    put("Country-specific GPR (42 econ.)", Dg, Y, XI)
    # unbalanced panel: every economy with at least one complete year
    ua = pd.read_csv(os.path.join(ROOT, "data", "panel_all.csv"))
    ua["growth_lead_gni"] = ua["growth_lead"]
    ua = prep(ua)
    ua = pd.concat([ua, pd.get_dummies(ua.year, prefix="yr", drop_first=True, dtype=float)], axis=1)
    put("Unbalanced panel (all economies with data)", ua, Y, XI)
    put("Country FE (within-country MMQR)", D, Y, XI, fe="iso3")
    R["rob"] = rob
    # stars in the geopolitical result without hubs and without COVID years together
    put("Excl. trade hubs and COVID outcome years", D[~D.iso3.isin(HUBS) & ~D.year.isin([2019, 2020])], Y,
        [x for x in XI if x not in ("yr_2019", "yr_2020")])
    R["rob_pooled"] = {t: R["pooled_inter"][t] for t in T3}

    # ---------------- heterogeneity: World Bank high income vs rest, and IMF advanced vs EMDE
    het = {}
    D["inc2"] = np.where(D.income == "High income", "Advanced (high income)", "Emerging & developing")
    for k, d in D.groupby("inc2"):
        het[k] = run_mmqr(d, Y, XB, taus=GRID)
        print("  het", k, het[k]["N"], flush=True)
    R["het"] = het
    hi = {}
    D["imf2"] = np.where(D.iso3.isin(IMF_ADV), "IMF advanced economies", "IMF EMDEs")
    for k, d in D.groupby("imf2"):
        hi[k] = run_mmqr(d, Y, XB, taus=GRID)
        print("  het imf", k, hi[k]["N"], flush=True)
    R["het_imf"] = hi
    het3 = {}
    for k, d in D.groupby("income"):
        if d.iso3.nunique() >= 20:
            het3[k] = run_mmqr(d, Y, XB, taus=TAUS, boot=False)
    R["het3"] = het3

    # ---------------- pre-sample readiness x common shocks, country + year FE (Section 4.5)
    print("shock design ...", flush=True)
    def shock_vars(d, pre, vix_col="vix_lead"):
        d = d.copy()
        d["AIpre"] = zs(d[pre])
        oy = d.year + 1                                    # outcome year
        d["covid"] = (oy == 2020).astype(float)
        d["energy"] = (oy == 2022).astype(float)
        d["gfc"] = (oy == 2009).astype(float)
        d["AIpre_x_covid"] = d.AIpre * d.covid
        d["AIpre_x_energy"] = d.AIpre * d.energy
        d["AIpre_x_gfc"] = d.AIpre * d.gfc
        d["AIpre_x_vix"] = d.AIpre * zs(d[vix_col])
        y0 = d.groupby("iso3").year.transform("min")
        inc0 = d.loc[d.year == y0].set_index("iso3").ln_gdppc
        d["INCpre"] = zs(d.iso3.map(inc0))                 # income at the start of the sample
        for k in ["covid", "energy", "gfc"]:
            d[f"INCpre_x_{k}"] = d.INCpre * d[k]
        d["INCpre_x_vix"] = d.INCpre * zs(d[vix_col])
        return d
    vix = pd.read_csv(os.path.join(ROOT, "data", "raw", "vix_annual.csv"))
    vl = vix.assign(year=vix.year - 1).rename(columns={"vix": "vix_lead"})
    DS = shock_vars(D.merge(vl, on="year", how="left"), "AIRI_pre")
    SX = ["AIpre_x_covid", "AIpre_x_energy", "AIpre_x_vix"]
    SI = [x.replace("AIpre", "INCpre") for x in SX]
    shock = {"ols": run_feols(DS, Y, SX + CTRL),
             "mmqr": run_mmqr(DS, Y, SX + CTRL + YD, taus=T3, fe="iso3"),
             "ols_inc": run_feols(DS, Y, SX + SI + CTRL),
             "mmqr_inc": run_mmqr(DS, Y, SX + SI + CTRL + YD, taus=T3, fe="iso3")}
    L_ = pd.read_csv(os.path.join(ROOT, "data", "panel_long.csv"))
    lo, hi_ = L_["growth_lead"].quantile([0.01, 0.99]); L_["growth_lead_w"] = L_["growth_lead"].clip(lo, hi_)
    L_ = shock_vars(L_.merge(vl, on="year", how="left"), "AIRI_pre_long")
    ydl = pd.get_dummies(L_.year, prefix="yr", drop_first=True, dtype=float); L_ = pd.concat([L_, ydl], axis=1)
    SXL = ["AIpre_x_gfc", "AIpre_x_covid", "AIpre_x_energy", "AIpre_x_vix"]
    shock["ols_long"] = run_feols(L_, Y, SXL + CTRL)
    shock["mmqr_long"] = run_mmqr(L_, Y, SXL + CTRL + list(ydl.columns), taus=T3, fe="iso3")
    SIL = [x.replace("AIpre", "INCpre") for x in SXL]
    shock["ols_long_inc"] = run_feols(L_, Y, SXL + SIL + CTRL)
    shock["mmqr_long_inc"] = run_mmqr(L_, Y, SXL + SIL + CTRL + list(ydl.columns), taus=T3, fe="iso3")
    R["shock"] = shock
    for k in ["ols", "ols_inc", "ols_long", "ols_long_inc"]:
        print("  ", k, dict(zip(shock[k]["X"][:4], np.round(shock[k]["b"][:4], 2))), np.round(shock[k]["p"][:4], 3), shock[k]["n"], flush=True)

    # ---------------- out-of-sample tail forecast: estimate on outcome years <= 2021, evaluate 2022-2024
    def oos(X):
        tr = sample(D[D.year <= 2020], Y, X + ["region"]); te = sample(D[D.year >= 2021], Y, X + ["region"])
        Xn = [x for x in X if not x.startswith("yr_")]
        e = mmqr(tr, Y, Xn, [0.05, 0.10], unit="region")
        a = pd.Series(e["a"], index=tr.region.values).groupby(level=0).mean()
        dd_ = pd.Series(e["d"], index=tr.region.values).groupby(level=0).mean()
        q = (a.reindex(te.region).values[:, None] + dd_.reindex(te.region).values[:, None] * e["q"][None, :]
             + te[Xn].values @ (e["beta"].T))
        return [pinball(te[Y].values, q[:, j], t) for j, t in enumerate([0.05, 0.10])], len(te)
    with_ai, n_te = oos(XI)
    without_ai, _ = oos([x for x in XI if x not in ("AI", "AIxPOL", "AIxFIN", "AIxGEO")])
    R["oos"] = {"with": with_ai, "without": without_ai, "n_test": n_te}
    print("oos", R["oos"], flush=True)

    with open(os.path.join(OUT, "results.pkl"), "wb") as f:
        pickle.dump(R, f)
    print("saved")
