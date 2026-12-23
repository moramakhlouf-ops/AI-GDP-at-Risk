"""Step 2 - Build the country-year panel, the AI Readiness Index (AIRI) and the three risk indices.
Output: data/panel.csv, output/sample_countries.csv, output/airi_weights.csv
"""
import os, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "output")
os.makedirs(OUT, exist_ok=True)
Y0, Y1 = 2016, 2024          # 2016 kept only for lags / credit change
N_TARGET = 150

# ---------------------------------------------------------------- WDI
names = [f[3:-4] for f in os.listdir(RAW) if f.startswith("wb_") and f.endswith(".csv") and f != "wb_countries.csv"]
panel = None
for n in names:
    d = pd.read_csv(os.path.join(RAW, f"wb_{n}.csv"))[["iso3", "year", n]]
    panel = d if panel is None else panel.merge(d, on=["iso3", "year"], how="outer")
meta = pd.read_csv(os.path.join(RAW, "wb_countries.csv")).dropna(subset=["region"])
panel = panel.merge(meta, on="iso3", how="inner")            # drops aggregates
panel = panel[(panel.year >= 2014) & (panel.year <= Y1)]

# ---------------------------------------------------------------- WGI
def wgi_from_api():
    p = os.path.join(RAW, "wgi_api.csv")
    if not os.path.exists(p):
        return None
    w = pd.read_csv(p).dropna(subset=["value"])
    if w.empty or w.year.max() < 2023:
        return None
    return w.pivot_table(index=["iso3", "year"], columns="ind", values="value").reset_index()

def wgi_from_xlsx():
    sheets = {"VoiceandAccountability": "VA", "Political StabilityNoViolence": "PV", "GovernmentEffectiveness": "GE",
              "RegulatoryQuality": "RQ", "RuleofLaw": "RL", "ControlofCorruption": "CC"}
    out = []
    for sh, ab in sheets.items():
        d = pd.read_excel(os.path.join(RAW, "wgi.xlsx"), sheet_name=sh, header=None)
        years, labels = d.iloc[13], d.iloc[14]
        body = d.iloc[15:]
        for j in range(2, d.shape[1]):
            if labels[j] == "Estimate":
                out.append(pd.DataFrame({"iso3": body[1].values, "year": int(years[j]), "ind": ab,
                                         "value": pd.to_numeric(body[j], errors="coerce").values}))
    w = pd.concat(out)
    return w.pivot_table(index=["iso3", "year"], columns="ind", values="value").reset_index()

wgi = wgi_from_api()
WGI_SOURCE = (open(os.path.join(RAW, "wgi_api_vintage.txt")).read() if os.path.exists(os.path.join(RAW, "wgi_api_vintage.txt"))
              else "World Bank API (latest vintage)")
if wgi is None:
    wgi = wgi_from_xlsx()
    WGI_SOURCE = "WGI 2023 update (through 2022), 2023-24 carried forward"
wgi = wgi.rename(columns={"PV": "pol_stability", "GE": "gov_effect", "RQ": "reg_quality",
                          "RL": "rule_of_law", "CC": "control_corr", "VA": "voice_acc"})
panel = panel.merge(wgi, on=["iso3", "year"], how="left")

# ---------------------------------------------------------------- GPR
g = pd.read_excel(os.path.join(RAW, "gpr.xls"))
g["year"] = pd.to_datetime(g["month"]).dt.year
ga = g.groupby("year").mean(numeric_only=True)
gpr_global = ga["GPR"].rename("gpr_global").reset_index()
gc = ga[[c for c in ga.columns if c.startswith("GPRC_")]].reset_index().melt(id_vars="year", var_name="iso3", value_name="gprc")
gc["iso3"] = gc["iso3"].str[5:]
panel = panel.merge(gpr_global, on="year", how="left").merge(gc, on=["iso3", "year"], how="left")

# ---------------------------------------------------------------- revision data (extra controls, AI-specific measure, shocks)
def _opt(fn, **kw):
    p = os.path.join(RAW, fn)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None

fs = pd.read_excel(os.path.join(RAW, "fiscal_space_2026.xlsx"), sheet_name="ggdy")
fs = fs.melt(id_vars=["Country Code"], value_vars=[c for c in fs.columns if str(c).isdigit()], var_name="year", value_name="gov_debt")
fs = fs.rename(columns={"Country Code": "iso3"}); fs["year"] = fs.year.astype(int)
fs["gov_debt"] = pd.to_numeric(fs.gov_debt, errors="coerce")
panel = panel.merge(fs, on=["iso3", "year"], how="left")
eci = _opt("eci_atlas.csv")
if eci is not None:
    panel = panel.merge(eci.groupby(["iso3", "year"]).eci.mean().reset_index(), on=["iso3", "year"], how="left")
strg = _opt("oxcgrt_stringency_annual.csv")
panel = panel.merge(strg, on=["iso3", "year"], how="left")
pubs = _opt("owid_ai_publications.csv").rename(columns={"code": "iso3", "num_articles__field_all": "ai_pubs"})[["iso3", "year", "ai_pubs"]]
panel = panel.merge(pubs.dropna(subset=["iso3"]), on=["iso3", "year"], how="left")
vix = _opt("vix_annual.csv")
panel = panel.merge(vix, on="year", how="left")
aipi = _opt("imf_aipi_2023.csv"); gairi = _opt("oxford_gairi_2023.csv")

# ---------------------------------------------------------------- gap filling (within country, slow-moving structural series only)
panel = panel.sort_values(["iso3", "year"])
slow = ["internet_users", "broadband", "mobile_subs", "secure_servers", "hightech_exports", "ict_service_exports",
        "tertiary_enrol", "electricity_access", "private_credit", "reserves_months", "trade_open", "investment",
        "gdppc_ppp", "pol_stability", "gov_effect", "reg_quality", "rule_of_law", "control_corr", "voice_acc",
        "resource_rents", "tourism_receipts", "gov_debt", "eci"]
filled_share = {}
for c in slow:
    before = panel[c].isna()
    panel[c] = panel.groupby("iso3")[c].transform(lambda s: s.interpolate(limit_direction="both", limit=3))
    filled_share[c] = float((before & panel[c].notna()).mean())
pd.Series(filled_share).to_csv(os.path.join(OUT, "imputation_share.csv"))

# ---------------------------------------------------------------- transforms
panel["ln_gdppc"] = np.log(panel["gdppc_ppp"])
panel["ln_servers"] = np.log1p(panel["secure_servers"])
panel["d_credit"] = panel.groupby("iso3")["private_credit"].diff()
# real private-credit growth (%): credit/GDP ratio growth x real GDP growth. Replaces the change in credit/GDP,
# which jumps mechanically when GDP falls (2020) and then 'predicts' the rebound.
panel["real_credit_growth"] = 100 * (panel["private_credit"] / panel.groupby("iso3")["private_credit"].shift(1)
                                     * (1 + panel["gdp_growth"] / 100) - 1)
panel["stringency_lead"] = panel.groupby("iso3")["stringency"].shift(-1).fillna(0)   # outcome-year COVID stringency (0 outside 2020-22)
panel["ai_pubs_pc"] = np.log1p(1e6 * panel["ai_pubs"] / panel["population"])          # AI publications per million people (log)
panel["gni_growth_lead"] = panel.groupby("iso3")["gni_growth"].shift(-1)
panel["ln_infl"] = np.sign(panel["inflation"]) * np.log1p(panel["inflation"].abs())
panel["ln_res"] = np.log1p(panel["reserves_months"])
panel["growth_lag"] = panel.groupby("iso3")["gdp_growth"].shift(1)
panel["growth_lead"] = panel.groupby("iso3")["gdp_growth"].shift(-1)
# pre-sample (2016) trade exposure for the geopolitical exposure index
expo = panel[panel.year == 2016][["iso3", "trade_open"]].rename(columns={"trade_open": "trade_2016"})
panel = panel.merge(expo, on="iso3", how="left")

# 2015-16 are kept so that a pre-sample AI readiness can be built with the same scaling (moments from 2017-2024 only)
est = panel[(panel.year >= 2015) & (panel.year <= Y1)].copy()
REF = (est.year >= 2017).values

def winsor(s, p=0.01):
    lo, hi = s[REF].quantile([p, 1 - p])
    return s.clip(lo, hi)

def z(s):
    s = winsor(s)
    return (s - s[REF].mean()) / s[REF].std()

# ---------------------------------------------------------------- AI Readiness Index (AIRI)
pillars = {
    "Digital infrastructure": ["internet_users", "broadband", "mobile_subs", "ln_servers", "electricity_access"],
    "Human capital": ["tertiary_enrol"],
    "Innovation & digital trade": ["hightech_exports", "ict_service_exports"],
    "Regulation & governance": ["gov_effect", "reg_quality"],
}
comp = sum(pillars.values(), [])
for c in comp:
    est["z_" + c] = z(est[c])
for p, cols in pillars.items():
    est["P_" + p] = est[["z_" + c for c in cols]].mean(axis=1, skipna=True)
pcols = ["P_" + p for p in pillars]
def airi_from(cols, max_missing=1):
    r = est[cols].mean(axis=1)
    r[est[cols].isna().sum(axis=1) > max_missing] = np.nan
    lo, hi = r[REF].quantile([0.0, 1.0])
    return 100 * (r - lo) / (hi - lo)
est["airi_raw"] = est[pcols].mean(axis=1)
est["AIRI"] = airi_from(pcols)                                    # 0-100 index (headline)
est["AIRI_ng"] = airi_from(pcols[:3])                             # without the governance pillar (overlaps with political risk)
est["P_Innovation_noict"] = est["z_hightech_exports"]
est["AIRI_noict"] = airi_from(["P_Digital infrastructure", "P_Human capital", "P_Innovation_noict", "P_Regulation & governance"])
# AI-readiness validation against external indices (2023 cross-section)
v23 = est[est.year == 2023][["iso3", "AIRI"]]
if aipi is not None and gairi is not None:
    v23 = v23.merge(aipi, on="iso3", how="left").merge(gairi, on="iso3", how="left")
    v23.to_csv(os.path.join(OUT, "airi_validation_2023.csv"), index=False)
# PCA alternative (first principal component of the 10 components)
Zm = est[["z_" + c for c in comp]]
ok = Zm.notna().all(axis=1)
C = np.cov(Zm[ok & REF].T.values)
vals, vecs = np.linalg.eigh(C)
v1 = vecs[:, -1] * np.sign(vecs[:, -1].sum())
est.loc[ok, "airi_pca"] = Zm[ok].values @ v1
Zr = Zm[ok & REF]
pd.DataFrame({"component": comp, "pc1_loading": v1, "share_var_pc1": vals[-1] / vals.sum()}).to_csv(
    os.path.join(OUT, "airi_weights.csv"), index=False)

# ---------------------------------------------------------------- risk indices (higher = riskier, z-scores)
est["POL"] = -(z(est["pol_stability"]) + z(est["control_corr"]) + z(est["voice_acc"])) / 3
fin_parts = pd.concat([z(est["ln_infl"]), -z(est["current_account"]), -z(est["ln_res"]), z(est["d_credit"])], axis=1)
fin_parts = pd.concat([z(est["ln_infl"]), -z(est["current_account"]), -z(est["ln_res"]), z(est["real_credit_growth"])], axis=1)
est["FIN"] = fin_parts.mean(axis=1).where(fin_parts.notna().sum(axis=1) >= 3)   # >=3 of 4 components
fin_old = pd.concat([z(est["ln_infl"]), -z(est["current_account"]), -z(est["ln_res"]), z(est["d_credit"])], axis=1)
est["FIN_dcredit"] = fin_old.mean(axis=1).where(fin_old.notna().sum(axis=1) >= 3)   # original credit-to-GDP change version
lg = np.log(est["gpr_global"])
est["GEO"] = ((lg - lg[REF].mean()) / lg[REF].std()) * (est["trade_2016"] / est["trade_2016"][REF].median())
est["GEO_country"] = np.log(est["gprc"])   # 44-country robustness measure
for c in ["POL", "FIN", "GEO", "FIN_dcredit"]:
    est[c] = (est[c] - est[c][REF].mean()) / est[c][REF].std()
# pre-sample AI readiness (2015-16 average) for the shock-interaction design
pre = est[est.year.isin([2015, 2016])].groupby("iso3")[["AIRI"]].mean().rename(columns={"AIRI": "AIRI_pre"})
est = est.merge(pre, on="iso3", how="left")
est = est[est.year >= 2017].copy()

# ---------------------------------------------------------------- sample selection
need = ["gdp_growth", "AIRI", "POL", "FIN", "GEO", "ln_gdppc", "investment", "trade_open", "pop_growth", "growth_lag"]
est["complete"] = est[need].notna().all(axis=1)
cov = est.groupby("iso3").agg(n=("complete", "sum"), gdppc=("gdppc_ppp", "mean"))
cov = cov[cov.n >= 5].sort_values(["n", "gdppc"], ascending=False)
keep = cov.head(N_TARGET).index
cov.to_csv(os.path.join(OUT, "country_coverage.csv"))
est[est.iso3.isin(est.groupby("iso3").complete.sum().loc[lambda s: s > 0].index)].to_csv(
    os.path.join(ROOT, "data", "panel_all.csv"), index=False)          # unbalanced panel: every country with >=1 complete year
est = est[est.iso3.isin(keep)].copy()
est.to_csv(os.path.join(ROOT, "data", "panel.csv"), index=False)
est.groupby(["iso3", "name", "region", "income"]).size().reset_index(name="years").to_csv(
    os.path.join(OUT, "sample_countries.csv"), index=False)
print("WGI source:", WGI_SOURCE)
print("countries:", est.iso3.nunique(), "obs:", len(est), "complete obs:", int(est.complete.sum()))
print(est[["gdp_growth", "AIRI", "POL", "FIN", "GEO"]].describe().round(2))
print(est[["AIRI", "POL", "FIN", "GEO", "ln_gdppc"]].corr().round(2))
open(os.path.join(OUT, "wgi_source.txt"), "w").write(WGI_SOURCE)
