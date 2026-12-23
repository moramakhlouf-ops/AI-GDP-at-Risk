# AI Readiness and Growth-at-Risk

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![Method](https://img.shields.io/badge/method-panel%20quantile%20regression-6f42c1) ![Bootstrap](https://img.shields.io/badge/inference-cluster%20bootstrap%20B%3D999-2ea44f) ![Data](https://img.shields.io/badge/data-150%20economies%2C%202017--2024-orange) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Is digital preparedness associated with smaller downside growth shocks under country risk?**

This is an empirical macroeconomics project. It applies the IMF Growth-at-Risk framework (Adrian et al., 2019) to 150 economies over 2017-2024. It asks whether readiness for artificial intelligence lifts the *lower tail* of the GDP growth distribution, and whether that link weakens under political, financial or geopolitical risk.

The whole pipeline is reproducible from public data with Python:
- automated downloads from the World Bank, IMF and other APIs;
- index construction with principal component analysis;
- method-of-moments panel quantile regression (MMQR);
- a parallel country-cluster bootstrap with 999 replications;
- 28 publication-quality 2D and 3D figures.

![Framework](figures/fig01_framework.png)

---

## Key results

| | Finding |
|---|---|
| **Lower tail** | Conditional on income, one s.d. more AI readiness (about 20 index points) is associated with a 5th-percentile growth rate **2.5 pp higher** (p < 0.05). It is 1.1 pp higher at the median and shows no effect at the 95th percentile. |
| **Asymmetry** | Readiness shifts the growth distribution up *and* narrows it (negative scale coefficient), but the gap between the 5th and 95th percentiles is not statistically significant (p = 0.15). |
| **Geopolitical risk** | Weakens the association in the lower half of the distribution (AI x GEO = -0.46** at Q05). This survives excluding trade hubs and the unrestricted quantile regression, but is driven by the 2020 shock. |
| **Financial risk** | Weakens the association below the median (AI x FIN = -0.61** at Q10). The evidence is modest. |
| **Political risk** | No robust moderating effect. |
| **Heterogeneity** | The association is concentrated in emerging and developing economies (Q05 = 2.68** under the IMF classification); it is small and insignificant in advanced economies. |
| **Forecasting** | Adding AI readiness cuts out-of-sample quantile loss by 5% at Q05 (2022-2024 holdout). |
| **Caveats** | The result is fragile to removing the governance pillar, controlling for tourism dependence, country fixed effects, and dropping the COVID years. A within-country pre-sample-readiness x common-shock design finds no robust protective effect once initial income is controlled for. The evidence is associational, not causal. |

### Selected figures

| Growth distribution, 2018-2024 | AI-readiness coefficient across quantiles |
|---|---|
| ![](figures/fig05_3d_density_by_year.png) | ![](figures/fig09_coef_paths_main.png) |
| **Growth-at-Risk surface: AI readiness x geopolitical risk** | **Predictive densities: low vs high AI readiness** |
| ![](figures/fig13_3d_gar_ai_geo.png) | ![](figures/fig18_predictive_densities.png) |
| **Marginal effect of AI readiness by quantile and risk level** | **Robustness across 23 specifications** |
| ![](figures/fig15_3d_marginal_effects.png) | ![](figures/fig24_robustness_forest.png) |
| **Country contributions to GaR (2023 conditions)** | **MMQR vs pooled quantile regression vs OLS** |
| ![](figures/fig26_country_gar_contrib.png) | ![](figures/fig28_estimator_comparison.png) |

All 28 figures are in [`figures/`](figures/).

---

## Methods

- **Outcome:** real GDP growth in t+1, winsorised at the 1st/99th percentiles. The raw outcome is used as a robustness check.
- **AI Readiness Index (AIRI):** PCA-weighted composite of 10 indicators in four pillars: digital infrastructure, human capital, innovation and digital trade, and regulation and governance. It correlates 0.90 with the IMF AI Preparedness Index and 0.89 with the Oxford Insights Government AI Readiness Index.
- **Risk indices:**
  - political risk from the World Bank Worldwide Governance Indicators (2026 update);
  - financial risk in the style of ICRG, built from inflation, the current account, reserves and real credit growth;
  - geopolitical risk as the Caldara-Iacoviello GPR index x trade openness.
- **Estimator:** MMQR (Machado and Santos Silva, 2019) with region and year fixed effects. Comparison estimators are pooled Koenker-Bassett QR, OLS and within-country MMQR.
- **Inference:** country-cluster bootstrap with B = 999, run in parallel with joblib. Also included are a bootstrap test of the tail difference and a joint Wald test of the location-scale restriction.
- **Predictive distributions:** Jones-Faddy skewed-t densities fitted to the predicted quantiles, with bootstrap confidence intervals.
- **Identification check:** pre-sample AI readiness x common shocks (2009 GFC, 2020 COVID-19, 2022 energy shock, VIX), with country and year fixed effects. It runs on the main panel and on a 2002-2023 long panel.

## Repository structure

```
code/
  01_fetch.py               download WDI, WGI, GPR, IMF and other raw data
  01b_fetch_wgi_api.py      latest WGI vintage from the World Bank API
  01c_fetch_revision.py     extra controls, ECI, stringency, VIX, AI publications, validation indices
  02_build.py               panel, AI Readiness Index (PCA), risk indices
  02b_build_long.py         2002-2023 long panel for the shock design
  03_estimate.py            MMQR, pooled QR, OLS, bootstrap, robustness, heterogeneity, shocks, out-of-sample
  04_figures.py             28 figures (matplotlib, 2D and 3D)
  05_tables.py              regression and descriptive tables (CSV)
  05b_observed_profiles.py  predictive distributions for observed country profiles
data/
  raw/                      downloaded source data
  panel.csv                 estimation panel (150 economies, 2017-2024)
  panel_all.csv             unbalanced panel
  panel_long.csv            long panel (2002-2023)
figures/                    all figures (PNG)
output/                     tables (CSV), fitted GaR, country contributions, validation
```

## Reproduce

```bash
pip install -r requirements.txt
python code/01_fetch.py && python code/01b_fetch_wgi_api.py && python code/01c_fetch_revision.py
python code/02_build.py && python code/02b_build_long.py
NJOBS=8 python code/03_estimate.py     # several hours with B = 999
python code/04_figures.py && python code/05_tables.py && python code/05b_observed_profiles.py
```

`output/results.pkl` (about 50 MB) is produced by step 3 and is not tracked.

## Data sources

All inputs are public:

- **World Development Indicators** and the **Worldwide Governance Indicators** (2026 update), from the World Bank. Licence: CC BY 4.0.
- **Geopolitical Risk index**: Caldara and Iacoviello (2022).
- **Fiscal space database**: Kose et al. (2022).
- **Economic Complexity Index**: Growth Lab at Harvard.
- **Oxford COVID-19 Government Response Tracker**: Hale et al. (2021).
- **AI publications**: Our World in Data / CSET. Licence: CC BY 4.0.
- **VIX**: Cboe.
- **Validation indices**: the IMF AI Preparedness Index and the Oxford Insights Government AI Readiness Index.

Each dataset stays under its provider's terms.

## Tech stack

Python · pandas · NumPy · SciPy · statsmodels · scikit-learn · joblib · matplotlib (incl. mplot3d) · REST and GraphQL APIs

## Licence

Code: MIT. Data: see the original providers.
