"""Step 2b - Long panel (2000-2024) for the pre-sample-readiness x common-shock design (Section 4.5).
AIRI-long uses the AIRI components available from 2000 (secure servers start only in 2010 and are left out).
Readiness is fixed at its 2000-01 average; regressor years 2002-2023 (outcome years 2003-2024).
Same 150 economies as the main sample. Output: data/panel_long.csv
"""
import os, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
LONG = os.path.join(RAW, "long")

panel = None
for f in os.listdir(LONG):
    n = f[3:-4]
    d = pd.read_csv(os.path.join(LONG, f))[["iso3", "year", n]]
    panel = d if panel is None else panel.merge(d, on=["iso3", "year"], how="outer")
keep = pd.read_csv(os.path.join(ROOT, "output", "sample_countries.csv"))[["iso3", "name", "region", "income"]]
panel = panel.merge(keep, on="iso3", how="inner")

w = pd.read_csv(os.path.join(RAW, "wgi_api.csv")).dropna(subset=["value"])
w = w.pivot_table(index=["iso3", "year"], columns="ind", values="value").reset_index()[["iso3", "year", "GE", "RQ"]]
panel = panel.merge(w, on=["iso3", "year"], how="left").sort_values(["iso3", "year"])
vix = pd.read_csv(os.path.join(RAW, "vix_annual.csv"))
panel = panel.merge(vix, on="year", how="left")

slow = ["internet_users", "broadband", "mobile_subs", "electricity_access", "tertiary_enrol", "hightech_exports",
        "ict_service_exports", "GE", "RQ", "investment", "trade_open", "gdppc_ppp"]
for c in slow:   # WGI is biennial before 2002 and some WDI series have gaps
    panel[c] = panel.groupby("iso3")[c].transform(lambda s: s.interpolate(limit_direction="both", limit=3))
panel["broadband"] = panel["broadband"].fillna(0).where(panel.year <= 2003, panel["broadband"])   # broadband ~0 before diffusion
panel["ln_gdppc"] = np.log(panel["gdppc_ppp"])
panel["growth_lag"] = panel.groupby("iso3")["gdp_growth"].shift(1)
panel["growth_lead"] = panel.groupby("iso3")["gdp_growth"].shift(-1)

def z(s, ref):
    lo, hi = s[ref].quantile([0.01, 0.99]); s = s.clip(lo, hi)
    return (s - s[ref].mean()) / s[ref].std()

ref = panel.year.between(2000, 2024)
pillars = {"dig": ["internet_users", "broadband", "mobile_subs", "electricity_access"], "hc": ["tertiary_enrol"],
           "inn": ["hightech_exports", "ict_service_exports"], "gov": ["GE", "RQ"]}
P = []
for k, cols in pillars.items():
    panel["P_" + k] = pd.concat([z(panel[c], ref) for c in cols], axis=1).mean(axis=1)
    P.append("P_" + k)
panel["airi_long"] = panel[P].mean(axis=1).where(panel[P].isna().sum(axis=1) <= 1)
pre = panel[panel.year.isin([2000, 2001])].groupby("iso3").airi_long.mean().rename("AIRI_pre_long")
panel = panel.merge(pre, on="iso3", how="left")
out = panel[panel.year.between(2002, 2023)].copy()
out.to_csv(os.path.join(ROOT, "data", "panel_long.csv"), index=False)
ok = out.dropna(subset=["growth_lead", "AIRI_pre_long", "growth_lag", "ln_gdppc", "investment", "trade_open", "pop_growth"])
print("long panel:", ok.iso3.nunique(), "countries,", len(ok), "obs,", ok.year.min(), "-", ok.year.max())
