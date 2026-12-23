"""Step 5 - Regression / descriptive tables (CSV + used by the paper builder)."""
import os, pickle, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")
R = pickle.load(open(os.path.join(OUT, "results.pkl"), "rb"))
L = R["LABEL"]


def star(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def coef_table(res, rows, ols=None):
    cols = [f"Q{int(t * 100):02d}" for t in res["taus"]]
    out = []
    for v in rows:
        k = res["X"].index(v)
        c, s = [], []
        for j in range(len(res["taus"])):
            c.append(f"{res['beta'][j, k]:.3f}{star(res['p'][j, k])}")
            s.append(f"({res['se'][j, k]:.3f})")
        if ols is not None:
            i = ols["X"].index(v)
            c.append(f"{ols['b'][i]:.3f}{star(ols['p'][i])}"); s.append(f"({ols['se'][i]:.3f})")
        out.append([L.get(v, v)] + c); out.append([""] + s)
    hdr = ["Variable"] + cols + (["OLS"] if ols is not None else [])
    return pd.DataFrame(out, columns=hdr)


def main():
    df = pd.read_csv(os.path.join(ROOT, "data", "panel.csv"))
    fit = pd.read_csv(os.path.join(OUT, "fitted_gar.csv"))
    # Table 1 descriptives (estimation sample)
    v = {"growth_lead": "GDP growth t+1 (%)", "growth_lead_w": "GDP growth t+1, winsorised (%)", "AIRI": "AI Readiness Index (0-100)", "POL": "Political risk (z)",
         "FIN": "Financial risk (z)", "GEO": "Geopolitical risk exposure (z)", "growth_lag": "Lagged growth (%)",
         "ln_gdppc": "ln GDP per capita (PPP)", "investment": "Investment (% GDP)", "trade_open": "Trade (% GDP)",
         "pop_growth": "Population growth (%)"}
    d = fit[list(v)]
    t1 = pd.DataFrame({"Variable": list(v.values()), "Obs.": d.count().values, "Mean": d.mean().values, "S.D.": d.std().values,
                       "P5": d.quantile(.05).values, "Median": d.median().values, "P95": d.quantile(.95).values,
                       "Skew": d.skew().values})
    t1.round(2).to_csv(os.path.join(OUT, "table1_descriptives.csv"), index=False)
    ols_b = {"X": [x for x in R["base"]["X"]], "b": R["ols_base"][0], "se": R["ols_base"][1], "p": R["ols_base"][2]}
    ols_i = {"X": [x for x in R["inter"]["X"]], "b": R["ols_inter"][0], "se": R["ols_inter"][1], "p": R["ols_inter"][2]}
    rows_b = ["AI", "POL", "FIN", "GEO"] + R["CTRL"]
    rows_i = ["AI", "POL", "FIN", "GEO", "AIxPOL", "AIxFIN", "AIxGEO"] + R["CTRL"]
    coef_table(R["base"], rows_b, ols_b).to_csv(os.path.join(OUT, "table2_baseline.csv"), index=False)
    coef_table(R["inter"], rows_i, ols_i).to_csv(os.path.join(OUT, "table3_interactions.csv"), index=False)
    # tail test
    tt = R["tail_test"]; X = R["inter"]["X"]
    t4 = pd.DataFrame([[L[x], tt["diff"][X.index(x)], tt["se"][X.index(x)], tt["p"][X.index(x)]] for x in rows_i[:7]],
                      columns=["Variable", "beta(0.05) - beta(0.95)", "Bootstrap s.e.", "p-value"])
    t4.round(3).to_csv(os.path.join(OUT, "table4_tail_test.csv"), index=False)
    # robustness
    rr = []
    for n, r in R["rob"].items():
        row = [n, r["N"], r["n"]]
        for v_ in ["AI", "AIxPOL", "AIxGEO"]:
            k = r["X"].index(v_)
            for j in range(3):
                row.append(f"{r['beta'][j, k]:.2f}{star(r['p'][j, k])}")
        rr.append(row)
    cols = ["Specification", "Econ.", "Obs."] + [f"{v_} Q{q}" for v_ in ["AI", "AIxPOL", "AIxGEO"] for q in ("05", "50", "95")]
    pd.DataFrame(rr, columns=cols).to_csv(os.path.join(OUT, "table5_robustness.csv"), index=False)
    # heterogeneity
    hh = []
    for n, h in list(R["het"].items()) + list(R.get("het_imf", {}).items()):
        k = h["X"].index("AI"); T = np.array(h["taus"])
        row = [n, h["N"]]
        for t in [0.05, 0.25, 0.5, 0.75, 0.95]:
            j = int(np.argmin(np.abs(T - t)))
            row.append(f"{h['beta'][j, k]:.2f}{star(h['p'][j, k])} ({h['se'][j, k]:.2f})")
        hh.append(row)
    pd.DataFrame(hh, columns=["Group", "Econ.", "Q05", "Q25", "Q50", "Q75", "Q95"]).to_csv(os.path.join(OUT, "table6_heterogeneity.csv"), index=False)
    # pre-sample readiness x common shocks (country + year FE)
    sh = R["shock"]; rows = []
    names = {"AIpre_x_gfc": "Pre-sample AI readiness x GFC (2009)", "AIpre_x_covid": "Pre-sample AI readiness x COVID-19 (2020)",
             "AIpre_x_energy": "Pre-sample AI readiness x energy shock (2022)", "AIpre_x_vix": "Pre-sample AI readiness x VIX (z)",
             "INCpre_x_gfc": "Initial income x GFC", "INCpre_x_covid": "Initial income x COVID-19",
             "INCpre_x_energy": "Initial income x energy shock", "INCpre_x_vix": "Initial income x VIX"}
    specs = [("ols", "OLS 2017-24"), ("ols_inc", "OLS 2017-24 + income x shocks"), ("mmqr_inc", "MMQR Q05 2017-24 + income x shocks"),
             ("ols_long", "OLS 2002-23"), ("ols_long_inc", "OLS 2002-23 + income x shocks"), ("mmqr_long_inc", "MMQR Q05 2002-23 + income x shocks")]
    for v, lab in names.items():
        r1, r2 = [lab], [""]
        for k, _ in specs:
            m = sh[k]
            if v not in m["X"]:
                r1.append(""); r2.append(""); continue
            i = m["X"].index(v)
            if k.startswith("ols"):
                b_, se_, p_ = m["b"][i], m["se"][i], m["p"][i]
            else:
                j = m["taus"].index(0.05); b_, se_, p_ = m["beta"][j, i], m["se"][j, i], m["p"][j, i]
            r1.append(f"{b_:.2f}{star(p_)}"); r2.append(f"({se_:.2f})")
        rows += [r1, r2]
    rows.append(["Observations"] + [str(sh[k]["n"]) for k, _ in specs])
    rows.append(["Economies"] + [str(sh[k]["N"]) for k, _ in specs])
    pd.DataFrame(rows, columns=["Variable"] + [l for _, l in specs]).to_csv(os.path.join(OUT, "table9_shock_design.csv"), index=False)
    # location-scale restriction test
    ls = R["ls_test"]; rows = []
    for i, v in enumerate(ls["vars"]):
        rows.append([L[v]] + [f"{ls['diff'][j, i]:.2f} ({ls['se'][j, i]:.2f}), p = {ls['p'][j, i]:.3f}" for j in range(len(ls["taus"]))])
    rows.append([f"Joint Wald chi2({ls['df']})", f"{ls['wald']:.2f}, p = {ls['p_joint']:.3f}", "", ""])
    pd.DataFrame(rows, columns=["Coefficient", "Q05", "Q50", "Q95"]).to_csv(os.path.join(OUT, "table_ls_test.csv"), index=False)
    print("tables done")


if __name__ == "__main__":
    main()
